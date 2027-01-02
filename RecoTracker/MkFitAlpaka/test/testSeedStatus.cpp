// The mkfit::Track::Status bit positions the seed kernels read and write (interface/seeds/SeedSoA.h): every field set
// alone on a Status and copied to 32 bits as packSeeds does must sit at the device shift and mask. Seeds longer than
// Track::Status::kMaxSeedHits keep that count, through packSeeds and the import's status update as through MkFitCore.
// A truncated seed keeps its last hit, and the import accepts only seed hits that are registered hits of their layer.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "DataFormats/Portable/interface/PortableHostCollection.h"
#include "HeterogeneousCore/AlpakaInterface/interface/host.h"
#include "RecoTracker/MkFitAlpaka/interface/StatusProduct.h"
#include "RecoTracker/MkFitAlpaka/interface/StatusReport.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/EventOfHitsSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/HitSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/seeds/SeedSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/seeds/SeedsHostPack.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/seeds/SeedFunctions.h"
#include "RecoTracker/MkFitCore/interface/Track.h"

namespace {

  uint32_t statusBits(mkfit::Track::Status const& status) {
    static_assert(sizeof(status) == sizeof(uint32_t), "packSeeds copies the Status into 32 bits");
    uint32_t bits;
    std::memcpy(&bits, &status, sizeof(bits));
    return bits;
  }

  int nFailed = 0;

  void check(bool good, const char* what) {
    nFailed += !good;
    std::printf("%s %s\n", good ? "ok  " : "FAIL", what);
  }

}  // namespace

int main() {
  using namespace mkfitdev;
  check(statusBits(mkfit::Track::Status()) == 0u, "default Status is all zero");
  {
    mkfit::Track::Status status;
    status.duplicate = true;
    check(statusBits(status) == kStatusDuplicateMask << kStatusDuplicateShift, "duplicate");
  }
  {
    mkfit::Track::Status status;
    status.algorithm = kStatusAlgorithmMask;
    check(statusBits(status) == kStatusAlgorithmMask << kStatusAlgorithmShift, "algorithm");
  }
  {
    mkfit::Track::Status status;
    status.n_seed_hits = kStatusNSeedHitsMask;
    check(statusBits(status) == kStatusNSeedHitsMask << kStatusNSeedHitsShift, "n_seed_hits");
  }
  {
    mkfit::Track::Status status;
    status.eta_region = kStatusEtaRegionMask;
    check(statusBits(status) == kStatusEtaRegionMask << kStatusEtaRegionShift, "eta_region");
  }
  // statusWithSeedHitsAndRegion = Track::setNSeedHits + setEtaRegion, other fields kept
  bool same = true;
  for (uint32_t nSeedHits = 0; nSeedHits <= kStatusNSeedHitsMask; ++nSeedHits) {
    for (uint32_t region = 0; region <= kStatusEtaRegionMask; ++region) {
      mkfit::Track::Status status;
      status.algorithm = 9;
      status.duplicate = true;
      const uint32_t before = statusBits(status);
      status.n_seed_hits = nSeedHits;
      status.eta_region = region;
      same = same && statusWithSeedHitsAndRegion(before, nSeedHits, region) == statusBits(status);
    }
  }
  check(same, "statusWithSeedHitsAndRegion");

  // counts past the field: Track::setNSeedHits caps them at Status::kMaxSeedHits
  same = true;
  for (int nSeedHits = 0; nSeedHits <= 2 * kStatusMaxSeedHits; ++nSeedHits) {
    mkfit::Track track;
    track.setNSeedHits(nSeedHits);
    same = same && nSeedHitsOfStatus(statusWithSeedHitsAndRegion(0u, nSeedHits, 0)) == track.getNSeedHits();
  }
  check(same, "seed-hit count capped as Track::setNSeedHits");

  // packSeeds + the import's status update (SeedKernels: setNSeedHits(nTotalHits()), setEtaRegion) vs
  // MkBuilder::import_seeds, for a seed longer than the old field and one longer than the row capacity
  {
    const int nHitsLong[] = {17, kMaxSeedHits + 3};
    mkfit::TrackVec in;
    for (int nHits : nHitsLong) {
      mkfit::Track track;
      for (int h = 0; h < nHits; ++h)
        track.addHitIdx(h, h / 2, 0.f);
      in.push_back(track);
    }
    const int nRows = in.size();
    const auto bytes = SeedSoA::computeDataSize(nRows);
    void* mem = std::aligned_alloc(SeedSoA::alignment, bytes);
    SeedSoA layout(static_cast<std::byte*>(mem), nRows);
    SeedSoAView seeds(layout);
    const std::vector<SeedTrackState> states(nRows);  // the states are not checked here
    packSeeds(in, states, seeds);
    const int region = 3;
    for (int i = 0; i < nRows; ++i) {
      mkfit::Track ref = in[i];
      ref.setNSeedHits(ref.nTotalHits());
      ref.setEtaRegion(region);
      const int nh = seeds[i].nHits();
      const int got = nSeedHitsOfStatus(statusWithSeedHitsAndRegion(seeds[i].status(), nh, region));
      const bool truncated = in[i].nTotalHits() > kMaxSeedHits;
      // a truncated row keeps kMaxSeedHits hits and that count; it is counted in nOverflowHits
      check(got == (truncated ? kMaxSeedHits : ref.getNSeedHits()) && nh == std::min(in[i].nTotalHits(), kMaxSeedHits),
            truncated ? "packSeeds + import, seed longer than the row: truncated" : "packSeeds + import, 17-hit seed");
      const HitOnTrack last = seeds[i].hits().hot[nh - 1];
      check(last.index == ref.getLastHitIdx() && last.layer == ref.getLastHitLyr(), "packSeeds keeps the last hit");
      if (!truncated)
        check(statusWithSeedHitsAndRegion(seeds[i].status(), nh, region) == statusBits(ref.getStatus()),
              "packSeeds + import, 17-hit seed: all status bits as MkFitCore");
    }
    check(seeds.nOverflowHits() == 1, "packSeeds counts the truncated seed");
    std::free(mem);
  }
  // seedHitRow: two pixel rows, then three strip rows; layer 0 is a pixel layer, layers 1 and 2 are strip layers
  {
    PortableHostCollection<HitSoA> hits(cms::alpakatools::host(), 5);
    PortableHostCollection<LayerSoA> layers(cms::alpakatools::host(), 3);
    auto hitsView = hits.view();
    auto layersView = layers.view();
    const int8_t layerOfRow[] = {0, -1, 1, 2, 1};
    for (int row = 0; row < 5; ++row)
      hitsView[row].layer() = layerOfRow[row];
    hitsView.nPixel() = 2;
    hitsView.nStrip() = 3;
    for (int layer = 0; layer < 3; ++layer) {
      layersView[layer].isPixel() = layer == 0;
      layersView[layer].hitBase() = layer == 0 ? 0 : 2;
    }
    auto rowOf = [&](int index, int layer) {
      return seeds::seedHitRow(HitOnTrack{index, layer}, hits.const_view(), layers.const_view());
    };
    check(rowOf(0, 0) == 0 && rowOf(0, 1) == 2 && rowOf(1, 2) == 3 && rowOf(2, 1) == 4, "rows of registered hits");
    check(rowOf(1, 0) == -1, "a hit without a layer");
    check(rowOf(2, 0) == -1, "a pixel index beyond the pixel rows");
    check(rowOf(3, 1) == -1, "a strip index beyond the strip rows");
    check(rowOf(1, 1) == -1, "a hit of another layer");
    check(rowOf(-1, 0) == -1 && rowOf(0, -1) == -1 && rowOf(0, 3) == -1, "no hit, no layer");
    SeedHits seedHits{};
    seedHits.hot[0] = HitOnTrack{0, 0};
    seedHits.hot[1] = HitOnTrack{0, 1};
    seedHits.hot[2] = HitOnTrack{1, 1};
    check(seeds::seedHitsRegistered(seedHits, 2, hits.const_view(), layers.const_view()) &&
              !seeds::seedHitsRegistered(seedHits, 3, hits.const_view(), layers.const_view()),
          "a seed with one bad hit");
  }
  // rejected seeds in the status product: MkFitCore rejects the ones with invalid errors too, not the ones with bad hits
  {
    MkFitStatus status{};
    status.counter[kSeedsBadErrors] = 1;
    check(isClean(status), "seeds with invalid errors leave the event clean");
    status.counter[kSeedsBadHits] = 1;
    check(!isClean(status), "seeds with bad hits do not");
  }
  std::printf("%s: %d check(s) failed\n", nFailed ? "FAIL" : "PASS", nFailed);
  return nFailed ? 1 : 0;
}
