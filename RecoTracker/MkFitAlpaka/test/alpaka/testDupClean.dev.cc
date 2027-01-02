// Runs the device duplicate cleaner of MkFitAlpaka (CleanAlgo::flagDuplicates) on the cases written by
// testMkFitAlpakaDupCleanMkFitCoreRef and compares its keep / remove decisions with MkFitCore's. Then the two pieces of
// its pair list that a list longer than 32 bits needs: the scan of the pair counts and the loop in tiles.
// Usage: testMkFitAlpakaDupClean<Backend> <mkfitcore_ref.bin>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <type_traits>
#include <vector>

#include <alpaka/alpaka.hpp>

#include "FWCore/Utilities/interface/stringize.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/devices.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/tracks/TrackSoADeviceCollection.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/DupCleanParams.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESConfig.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackSoAHostCollection.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/clean/CleanAlgo.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/clean/CleanKernels.h"
#include "RecoTracker/MkFitAlpaka/test/dupCleanTestIO.h"

using namespace ALPAKA_ACCELERATOR_NAMESPACE;
using namespace ::mkfitdev::dupcleantest;
namespace mkd = ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev;

namespace {

  // the cleaner parameters as the build module makes them from the ES configuration
  ::mkfitdev::clean::DupCleanParams makeParams(CaseConfig const& config) {
    ::mkfitdev::ESConfig cfg;
    std::memset(&cfg, 0, sizeof(cfg));
    cfg.duplicate_cleaner = ::mkfitdev::DuplicateCleaner(config.cleaner);
    cfg.dc_fracSharedHits = config.fracSharedHits;
    cfg.dc_drth_central = config.drthCentral;
    cfg.dc_drth_obarrel = config.drthObarrel;
    cfg.dc_drth_forward = config.drthForward;
    cfg.dc_fracSharedHitsLowPt = config.fracSharedHitsLowPt;
    cfg.dc_lowPtRampStart = config.lowPtRampStart;
    cfg.dc_lowPtRampEnd = config.lowPtRampEnd;
    cfg.dc_lowPtMaxRelDiffInvPt = config.lowPtMaxRelDiffInvPt;
    cfg.dc_lowPtRequireSameCharge = config.lowPtRequireSameCharge != 0;
    cfg.dc_lowPtMaxD0 = config.lowPtMaxD0;
    cfg.dc_lowPtMaxDRTimesPt = config.lowPtMaxDRTimesPt;
    cfg.dc_minUniqueHitsToKeep = config.minUniqueHitsToKeep;
    cfg.dc_minPtUniqueHitsToKeep = config.minPtUniqueHitsToKeep;
    for (int word = 0; word < 4; ++word)
      cfg.pixel_layer_mask[word] = config.pixelLayers[word];
    ::mkfitdev::clean::DupCleanParams params = ::mkfitdev::clean::makeDupCleanParams(cfg);
    params.bsX = config.bsX;
    params.bsY = config.bsY;
    return params;
  }

  const char* cleanerName(int cleaner) {
    switch (::mkfitdev::DuplicateCleaner(cleaner)) {
      case ::mkfitdev::DuplicateCleaner::SharedHitsPixelSeed:
        return "phase1:clean_duplicates_sharedhits_pixelseed";
      case ::mkfitdev::DuplicateCleaner::SharedHitsPixelPriority:
        return "phase2:clean_duplicates_sharedhits_pixelpriority";
      case ::mkfitdev::DuplicateCleaner::SharedHitsPixelPriorityPtAdaptive:
        return "phase2:clean_duplicates_sharedhits_pixelpriority_ptadaptive";
      default:
        return "?";
    }
  }

  // visits[g] = how often forEachOfLongRange passed g
  struct KernelCountVisits {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc, int* visits, uint64_t n, uint32_t tileSize) const {
      mkd::clean::forEachOfLongRange(
          acc, n, [&](uint64_t g) { alpaka::atomicAdd(acc, &visits[g], 1, alpaka::hierarchy::Grids{}); }, tileSize);
    }
  };

  constexpr bool kCpu = std::is_same_v<Device, alpaka::DevCpu>;

  // The offsets of pair counts whose sum exceeds 32 bits
  bool checkLongScan(Queue& queue) {
    constexpr int kTracks = 1000;
    constexpr int kPairsPerTrack = 1 << 23;
    static_assert(uint64_t(kTracks) * kPairsPerTrack > std::numeric_limits<uint32_t>::max());
    auto counts = cms::alpakatools::make_host_buffer<int[]>(queue, kTracks);
    std::fill_n(counts.data(), kTracks, kPairsPerTrack);
    auto countsD = cms::alpakatools::make_device_buffer<int[]>(queue, kTracks);
    alpaka::memcpy(queue, countsD, counts);
    auto offsetsD = cms::alpakatools::make_device_buffer<uint64_t[]>(queue, kTracks + 1);
    const uint32_t threads = kCpu ? 1 : mkd::clean::kScanThreads;
    alpaka::exec<Acc1D>(queue,
                        cms::alpakatools::make_workdiv<Acc1D>(1, threads),
                        mkd::clean::KernelScanOneBlock{},
                        countsD.data(),
                        offsetsD.data(),
                        static_cast<const int32_t*>(nullptr),
                        kTracks);
    auto offsets = cms::alpakatools::make_host_buffer<uint64_t[]>(queue, kTracks + 1);
    alpaka::memcpy(queue, offsets, offsetsD);
    alpaka::wait(queue);
    for (int track = 0; track <= kTracks; ++track)
      if (offsets[track] != uint64_t(track) * kPairsPerTrack)
        return false;
    return true;
  }

  // Every element of a range of several tiles is passed once, on a grid smaller than a tile as the cleaner's
  bool checkTiledLoop(Queue& queue) {
    constexpr uint32_t kTile = 4096;
    for (uint64_t n : {uint64_t(0), uint64_t(1), uint64_t(kTile), uint64_t(3 * kTile + 17)}) {
      const uint32_t rows = n + 1;
      auto visitsD = cms::alpakatools::make_device_buffer<int[]>(queue, rows);
      alpaka::memset(queue, visitsD, 0);
      alpaka::exec<Acc1D>(
          queue, cms::alpakatools::make_workdiv<Acc1D>(8, 64), KernelCountVisits{}, visitsD.data(), n, kTile);
      auto visits = cms::alpakatools::make_host_buffer<int[]>(queue, rows);
      alpaka::memcpy(queue, visits, visitsD);
      alpaka::wait(queue);
      for (uint32_t row = 0; row < rows; ++row)
        if (visits[row] != (row < n ? 1 : 0))
          return false;
    }
    return true;
  }

  struct Counts {
    int cases = 0;
    int tracks = 0;
    int removed = 0;
    int mismatches = 0;
    int orderMismatches = 0;  // cases whose compacted output differs from remove_duplicates
  };

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <mkfitcore_ref.bin>\n", argv[0]);
    return 1;
  }
  const auto& devices = cms::alpakatools::devices<Platform>();
  if (devices.empty()) {
    std::printf("SKIP %s: no device\n", EDM_STRINGIZE(ALPAKA_ACCELERATOR_NAMESPACE));
    return 0;
  }
  std::FILE* file = std::fopen(argv[1], "rb");
  std::vector<Case> cases;
  if (!file || !readCases(file, cases)) {
    std::fprintf(stderr, "cannot read %s\n", argv[1]);
    return 1;
  }
  std::fclose(file);
  if (cases.empty()) {
    std::printf("FAIL %s: no cases in %s\n", EDM_STRINGIZE(ALPAKA_ACCELERATOR_NAMESPACE), argv[1]);
    return 3;
  }

  Queue queue(devices[0]);
  std::map<int, Counts> counts;  // per cleaner
  int nMismatchTotal = 0;
  for (auto const& entry : cases) {
    const int n = entry.tracks.size();
    ::mkfitdev::TrackSoAHostCollection host(queue, n);
    std::memset(host.buffer().data(), 0, alpaka::getExtentProduct(host.buffer()));
    auto view = host.view();
    view.nTracks() = n;
    for (int i = 0; i < n; ++i) {
      TrackRec const& rec = entry.tracks[i];
      if (rec.hits.size() > size_t(::mkfitdev::kMaxTrkHits)) {
        std::fprintf(stderr, "track with %d hits > kMaxTrkHits\n", int(rec.hits.size()));
        return 1;
      }
      for (int k = 0; k < 6; ++k)
        view[i].params().v[k] = rec.par[k];
      view[i].charge() = rec.charge;
      view[i].label() = rec.label;
      view[i].score() = rec.score;
      view[i].nTotalHits() = rec.hits.size();
      view[i].nFoundHits() = rec.nFoundHits;
      view[i].chi2() = float(i);  // carries the input index through the compaction, as in the reference
      for (size_t h = 0; h < rec.hits.size(); ++h) {
        view[i].hits().hot[h].index = rec.hits[h].index;
        view[i].hits().hot[h].layer = rec.hits[h].layer;
      }
    }
    mkd::TrackSoADeviceCollection device(queue, n);
    alpaka::memcpy(queue, device.buffer(), host.buffer());
    mkd::clean::CleanAlgo algo(queue, n);
    algo.flagDuplicates(queue, device.view(), makeParams(entry.config));
    mkd::TrackSoADeviceCollection kept(queue, n);
    algo.removeDuplicates(queue, device.const_view(), kept.view());
    ::mkfitdev::TrackSoAHostCollection keptHost(queue, n);
    alpaka::memcpy(queue, host.buffer(), device.buffer());
    alpaka::memcpy(queue, keptHost.buffer(), kept.buffer());
    alpaka::wait(queue);

    Counts& count = counts[entry.config.cleaner];
    ++count.cases;
    for (int i = 0; i < n; ++i) {
      const bool removed = host.const_view()[i].duplicate() != 0;
      ++count.tracks;
      count.removed += removed;
      if (removed == (entry.tracks[i].keep != 0)) {
        ++count.mismatches;
        ++nMismatchTotal;
      }
    }
    // the compacted rows: remove_duplicates' order
    bool sameOrder = keptHost.const_view().nTracks() == int(entry.keptOrder.size());
    for (int k = 0; sameOrder && k < int(entry.keptOrder.size()); ++k)
      sameOrder = int(keptHost.const_view()[k].chi2()) == entry.keptOrder[k];
    if (!sameOrder) {
      ++count.orderMismatches;
      ++nMismatchTotal;
    }
  }
  for (auto const& [cleaner, count] : counts)
    std::printf(
        "%-60s cases %4d tracks %7d removed %6d decisions differing from MkFitCore %d, compacted orders differing %d\n",
        cleanerName(cleaner),
        count.cases,
        count.tracks,
        count.removed,
        count.mismatches,
        count.orderMismatches);
  std::printf("%s %s: %d decision(s) or compacted case(s) differ from MkFitCore\n",
              nMismatchTotal ? "FAIL" : "PASS",
              EDM_STRINGIZE(ALPAKA_ACCELERATOR_NAMESPACE),
              nMismatchTotal);
  const bool longScan = checkLongScan(queue), tiledLoop = checkTiledLoop(queue);
  std::printf("%s %s: scan of pair counts with a sum above 32 bits\n",
              longScan ? "PASS" : "FAIL",
              EDM_STRINGIZE(ALPAKA_ACCELERATOR_NAMESPACE));
  std::printf("%s %s: loop in tiles\n", tiledLoop ? "PASS" : "FAIL", EDM_STRINGIZE(ALPAKA_ACCELERATOR_NAMESPACE));
  return nMismatchTotal || !longScan || !tiledLoop ? 3 : 0;
}
