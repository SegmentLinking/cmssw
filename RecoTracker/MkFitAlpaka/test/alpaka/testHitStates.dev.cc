// The per-hit smoothed states of the device final fit (runFinalFit with storeHitStates) against MkFitCore's
// (testHitStatesMkFitCoreRef.cpp) on the same synthetic tracks, within the gate of compareGate.h:
//  - the fit: the outcome per track, then per hit the validity and kind and, where both are valid, the local parameters
//    (testProp's convention: q/p relative, slopes and positions absolute below one), the errors and the chi2;
//  - the smoother alone: final_fit::smooth_local_states on MkFitCore's own two input states, in units of sigma;
//  - negative control: the forward updated state in place of the smoothed one between the end hits must fail the gate.
// Usage: testMkFitAlpakaHitStates<Backend> mkfitcore_ref.bin

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <alpaka/alpaka.hpp>

#include "DataFormats/Portable/interface/PortableHostCollection.h"
#include "DataFormats/Portable/interface/PortableHostObject.h"
#include "DataFormats/Portable/interface/alpaka/PortableCollection.h"
#include "FWCore/Utilities/interface/stringize.h"
#include "HeterogeneousCore/AlpakaInterface/interface/CopyToDevice.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/devices.h"
#include "HeterogeneousCore/AlpakaInterface/interface/host.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "RecoTracker/MkFitAlpaka/interface/SupportedConfig.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESData.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESLayouts.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/HitSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackHitStatesSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackSoA.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/fit/FitTracks.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/prop/KalmanUtilsMPlex.h"
#include "RecoTracker/MkFitAlpaka/test/compareGate.h"
#include "RecoTracker/MkFitAlpaka/test/hitStatesTestIO.h"
#include "RecoTracker/MkFitCore/interface/HitStateOnTrack.h"

namespace dev = ALPAKA_ACCELERATOR_NAMESPACE;
using namespace mkfitdev::hitstatestest;
using namespace mkfitdev::comparetest;
using mkfit::HitStateOnTrack;

namespace ALPAKA_ACCELERATOR_NAMESPACE::hitstatestest {

  // one combination of the smoother: inputs (forward updated, backward predicted), outputs (smoothed, ok)
  struct SmoothRec {
    float xf[5], cf[15], xb[5], cb[15];
    float xs[5], cs[15];
    int ok;
  };

  class KernelSmooth {
  public:
    ALPAKA_FN_ACC void operator()(Acc1D const& acc, SmoothRec* recs, int n) const {
      for (int32_t i : cms::alpakatools::uniform_elements(acc, n)) {
        SmoothRec& r = recs[i];
        ::mkfitdev::MPlex5V<1> xf, xb, xs;
        ::mkfitdev::MPlex5S<1> cf, cb, cs;
        ::mkfitdev::MPlexQI<1> ok;
        for (int a = 0; a < 5; ++a) {
          xf.At(0, a, 0) = r.xf[a];
          xb.At(0, a, 0) = r.xb[a];
          for (int b = 0; b <= a; ++b) {
            cf.At(0, a, b) = r.cf[a * (a + 1) / 2 + b];
            cb.At(0, a, b) = r.cb[a * (a + 1) / 2 + b];
          }
        }
        mkfitdev::final_fit::smooth_local_states(xf, cf, xb, cb, xs, cs, ok, 1);
        for (int a = 0; a < 5; ++a) {
          r.xs[a] = xs.constAt(0, a, 0);
          for (int b = 0; b <= a; ++b)
            r.cs[a * (a + 1) / 2 + b] = cs.constAt(0, a, b);
        }
        r.ok = ok.constAt(0, 0, 0);
      }
    }
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::hitstatestest

namespace {

  // chi2 relative to max(|ref|, 1): a hit's chi2 at the end of a fit is often far below one, where a relative
  // difference only amplifies the rounding the whole fit leaves in it
  constexpr double kChi2MinScale = 1.;

  double relDiff(double val, double ref, double minScale) {
    return std::abs(val - ref) / std::max(std::abs(ref), minScale);
  }

  struct Distribution {
    std::vector<double> values;
    double quantile(double fraction) const {
      if (values.empty())
        return 0.;
      std::vector<double> sorted(values);
      std::sort(sorted.begin(), sorted.end());
      return sorted[std::min<std::size_t>(sorted.size() - 1, std::size_t(fraction * sorted.size()))];
    }
    bool inGate() const { return quantile(0.5) <= kMaxMedianDiff && quantile(0.99) <= kMaxQ99Diff; }
    void print(const char* name, bool gated = true) const {
      std::printf("    %-9s n %6zu q50 %.2e q90 %.2e q99 %.2e q99.9 %.2e max %.2e%s\n",
                  name,
                  values.size(),
                  quantile(0.5),
                  quantile(0.9),
                  quantile(0.99),
                  quantile(0.999),
                  quantile(1.),
                  !gated || inGate() ? "" : "  OUTSIDE THE GATE");
    }
  };

  // the largest local parameter difference as testProp's: q/p relative, the slopes and the positions absolute below one
  double parDiff(const float* got, const float* ref) {
    double diff = relDiff(got[0], ref[0], 1e-6);
    for (int i = 1; i < 5; ++i)
      diff = std::max(diff, relDiff(got[i], ref[i], 1.));
    return diff;
  }

  // the largest parameter difference in units of the reference state's own sigma
  double parPull(const float* got, const HitStateOnTrack& ref) {
    double pull = 0.;
    for (int i = 0; i < 5; ++i)
      pull = std::max(pull, std::abs(double(got[i]) - ref.par[i]) / std::sqrt(double(ref.err[i * (i + 3) / 2])));
    return pull;
  }

  double errNorm(const float* got, const float* ref) {
    double diff2 = 0., ref2 = 0.;
    for (int k = 0; k < 15; ++k) {
      diff2 += (double(got[k]) - ref[k]) * (double(got[k]) - ref[k]);
      ref2 += double(ref[k]) * ref[k];
    }
    return std::sqrt(diff2 / ref2);
  }

  template <typename Layout>
  std::shared_ptr<const PortableHostCollection<Layout>> fromBlob(int32_t rows, std::vector<std::byte> const& blob) {
    auto coll = std::make_shared<PortableHostCollection<Layout>>(cms::alpakatools::host(), rows);
    if (blob.size() != std::size_t(Layout::computeDataSize(rows)))
      return nullptr;
    std::memcpy(coll->buffer().data(), blob.data(), blob.size());
    return coll;
  }

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::printf("usage: %s mkfitcore_ref.bin\n", argv[0]);
    return 1;
  }
  FitEvent ev;
  if (!readFile(argv[1], ev) || ev.esBlobs.size() != 4 || ev.esRows.size() != 4 || ev.in.size() != ev.ref.size()) {
    std::printf("cannot read %s\n", argv[1]);
    return 2;
  }
  auto const& devices = cms::alpakatools::devices<dev::Platform>();
  if (devices.empty()) {
    std::printf("No devices available for the %s backend, skipping.\n", EDM_STRINGIZE(ALPAKA_ACCELERATOR_NAMESPACE));
    return 0;
  }
  dev::Queue queue(devices[0]);

  // the ES of the reference, on the device
  auto config = std::make_shared<PortableHostObject<mkfitdev::ESConfig>>(cms::alpakatools::host());
  config->value() = ev.config;
  const mkfitdev::ESDataHost esHost(fromBlob<mkfitdev::LayerInfoSoA>(ev.esRows[0], ev.esBlobs[0]),
                                    fromBlob<mkfitdev::ModuleInfoSoA>(ev.esRows[1], ev.esBlobs[1]),
                                    fromBlob<mkfitdev::DetIdMapSoA>(ev.esRows[2], ev.esBlobs[2]),
                                    fromBlob<mkfitdev::MaterialSoA>(ev.esRows[3], ev.esBlobs[3]),
                                    config,
                                    config,
                                    ev.sizes);
  if (!esHost.layers || !esHost.modules || !esHost.detIdMap || !esHost.material) {
    std::printf("ES blobs of %s do not match the layouts\n", argv[1]);
    return 2;
  }
  mkfitdev::checkSupportedFitConfig(esHost.hostConfigValue());
  const auto es = cms::alpakatools::CopyToDevice<mkfitdev::ESDataHost>::copyAsync(queue, esHost);

  // hits (pixel wrapper rows first) and input tracks
  const int nHits = ev.hits.size(), nTracks = ev.in.size();
  PortableHostCollection<mkfitdev::HitSoA> hHits(cms::alpakatools::host(), nHits);
  for (int i = 0; i < nHits; ++i) {
    auto row = hHits.view()[i];
    const HitRec& h = ev.hits[i];
    row.x() = h.x;
    row.y() = h.y;
    row.z() = h.z;
    row.e00() = h.err[0];
    row.e10() = h.err[1];
    row.e11() = h.err[2];
    row.e20() = h.err[3];
    row.e21() = h.err[4];
    row.e22() = h.err[5];
    row.packed() = h.packed;
    row.layer() = h.layer;
  }
  hHits.view().nPixel() = ev.nPixel;
  hHits.view().nStrip() = nHits - ev.nPixel;
  PortableHostCollection<mkfitdev::TrackSoA> hTracks(cms::alpakatools::host(), nTracks);
  std::memset(hTracks.buffer().data(), 0, alpaka::getExtentProduct(hTracks.buffer()));
  for (int t = 0; t < nTracks; ++t) {
    auto row = hTracks.view()[t];
    const TrackRec& in = ev.in[t];
    std::copy(in.par, in.par + 6, row.params().v);
    std::copy(in.err, in.err + 21, row.errors().v);
    row.charge() = in.charge;
    row.chi2() = in.chi2;
    row.label() = in.label;
    row.nTotalHits() = in.nTotalHits;
    row.nFoundHits() = in.nFoundHits;
    std::copy(in.hot, in.hot + in.nTotalHits, row.hits().hot);
  }
  hTracks.view().nTracks() = nTracks;
  dev::PortableCollection<mkfitdev::HitSoA> dHits(queue, nHits);
  dev::PortableCollection<mkfitdev::TrackSoA> dTracks(queue, nTracks);
  dev::PortableCollection<mkfitdev::TrackHitStatesSoA> dStates(queue, nTracks);
  alpaka::memcpy(queue, dHits.buffer(), hHits.const_buffer());
  alpaka::memcpy(queue, dTracks.buffer(), hTracks.const_buffer());
  auto dCounters = cms::alpakatools::make_device_buffer<dev::mkfitdev::fit::FitCounters>(queue);
  alpaka::memset(queue, dCounters, 0);

  dev::mkfitdev::fit::runFinalFit(queue,
                                  es.view(),
                                  dHits.const_view(),
                                  ev.nPixel,
                                  dTracks.view(),
                                  nTracks,
                                  dCounters.data(),
                                  false,
                                  {},
                                  nullptr,
                                  nullptr,
                                  dStates.view().metadata().addressOf_hitStates(),
                                  // MkBuilder::FitOutlierRejection's defaults, as in the reference
                                  dev::mkfitdev::fit::FitOptions{20.f, 3, 0.3f});

  PortableHostCollection<mkfitdev::TrackSoA> gotTracks(queue, nTracks);
  PortableHostCollection<mkfitdev::TrackHitStatesSoA> gotStates(queue, nTracks);
  auto hCounters = cms::alpakatools::make_host_buffer<dev::mkfitdev::fit::FitCounters>(queue);
  alpaka::memcpy(queue, gotTracks.buffer(), dTracks.const_buffer());
  alpaka::memcpy(queue, gotStates.buffer(), dStates.const_buffer());
  alpaka::memcpy(queue, hCounters, dCounters);
  alpaka::wait(queue);

  // per track: the same outcome (hit list after the outlier removal, failed or not); then per hit position
  int sameOutcome = 0, refitted = 0, nPos = 0, sameValidKind = 0, nBitwise = 0;
  int kinds[3] = {0, 0, 0};
  Distribution fitPar, fitErr, fitChi2, fitPull, ctrlPar, ctrlPull;
  std::vector<dev::hitstatestest::SmoothRec> smooth;
  std::vector<const HitStateOnTrack*> smoothRef;
  for (int t = 0; t < nTracks; ++t) {
    const RefRec& ref = ev.ref[t];
    const auto row = gotTracks.const_view()[t];
    bool same = row.nTotalHits() == ref.out.nTotalHits && row.nFoundHits() == ref.out.nFoundHits &&
                (row.chi2() < 0.f) == (ref.out.chi2 < 0.f);
    for (int k = 0; same && k < ref.out.nTotalHits; ++k)
      same = row.hits().hot[k].index == ref.out.hot[k].index && row.hits().hot[k].layer == ref.out.hot[k].layer;
    if (!same)
      continue;
    ++sameOutcome;
    refitted += ref.out.nFoundHits < ev.in[t].nFoundHits;
    const auto& states = gotStates.const_view()[t].hitStates().states;
    for (int k = 0; k < ref.out.nTotalHits; ++k) {
      const HitStateOnTrack& got = states[k];
      const HitStateOnTrack& want = ref.smoothed[k];
      ++nPos;
      if (got.valid != want.valid || got.kind != want.kind)
        continue;
      ++sameValidKind;
      if (!want.valid)
        continue;
      ++kinds[int(want.kind)];
      nBitwise += std::memcmp(got.par, want.par, sizeof(got.par)) == 0 &&
                  std::memcmp(got.err, want.err, sizeof(got.err)) == 0 && got.chi2 == want.chi2;
      fitPar.values.push_back(got.pzSign == want.pzSign ? parDiff(got.par, want.par) : 1.);
      fitErr.values.push_back(errNorm(got.err, want.err));
      fitChi2.values.push_back(relDiff(got.chi2, want.chi2, kChi2MinScale));
      fitPull.values.push_back(parPull(got.par, want));
      if (want.kind == HitStateOnTrack::Combined && ref.fwd[k].valid && ref.bwd[k].valid) {
        ctrlPar.values.push_back(parDiff(ref.fwd[k].par, want.par));
        ctrlPull.values.push_back(parPull(ref.fwd[k].par, want));
        dev::hitstatestest::SmoothRec rec{};
        std::copy(ref.fwd[k].par, ref.fwd[k].par + 5, rec.xf);
        std::copy(ref.fwd[k].err, ref.fwd[k].err + 15, rec.cf);
        std::copy(ref.bwd[k].par, ref.bwd[k].par + 5, rec.xb);
        std::copy(ref.bwd[k].err, ref.bwd[k].err + 15, rec.cb);
        smooth.push_back(rec);
        smoothRef.push_back(&want);
      }
    }
  }

  // the smoother on MkFitCore's own inputs
  const int nSmooth = smooth.size();
  Distribution smPull, smErr;
  int smOk = 0;
  if (nSmooth > 0) {
    auto hSmooth = cms::alpakatools::make_host_buffer<dev::hitstatestest::SmoothRec[]>(queue, nSmooth);
    std::copy(smooth.begin(), smooth.end(), hSmooth.data());
    auto dSmooth = cms::alpakatools::make_device_buffer<dev::hitstatestest::SmoothRec[]>(queue, nSmooth);
    alpaka::memcpy(queue, dSmooth, hSmooth);
    constexpr uint32_t kThreads = 64;
    const auto wd = cms::alpakatools::make_workdiv<dev::Acc1D>(
        cms::alpakatools::divide_up_by(uint32_t(nSmooth), kThreads), kThreads);
    alpaka::exec<dev::Acc1D>(queue, wd, dev::hitstatestest::KernelSmooth{}, dSmooth.data(), nSmooth);
    alpaka::memcpy(queue, hSmooth, dSmooth);
    alpaka::wait(queue);
    for (int i = 0; i < nSmooth; ++i) {
      const auto& r = hSmooth.data()[i];
      smOk += r.ok != 0;
      smPull.values.push_back(parPull(r.xs, *smoothRef[i]));
      smErr.values.push_back(errNorm(r.cs, smoothRef[i]->err));
    }
  }

  const double fOutcome = nTracks ? double(sameOutcome) / nTracks : 0.;
  const double fValidKind = nPos ? double(sameValidKind) / nPos : 0.;
  std::printf(
      "%s: %d tracks, same outcome %.5f (%d with hits removed and refitted), %d hit positions, same "
      "validity and kind %.5f, valid Combined / ForwardOnly / BackwardOnly %d / %d / %d, bitwise %.5f, counters "
      "overflow %d mismatch %d\n",
      EDM_STRINGIZE(ALPAKA_ACCELERATOR_NAMESPACE),
      nTracks,
      fOutcome,
      refitted,
      nPos,
      fValidKind,
      kinds[0],
      kinds[1],
      kinds[2],
      fitPar.values.empty() ? 0. : double(nBitwise) / fitPar.values.size(),
      hCounters.data()->nOverflow,
      hCounters.data()->nHitCountMismatch);
  fitPar.print("params");
  fitErr.print("errors");
  fitChi2.print("chi2");
  std::printf("  the same parameters in units of the reference sigma (not gated):\n");
  fitPull.print("|d|/sigma", false);
  std::printf("  the smoother alone on MkFitCore's inputs, %d combinations, ok %d:\n", nSmooth, smOk);
  smPull.print("|d|/sigma");
  smErr.print("errors");
  std::printf("  negative control, the forward updated state in place of the smoothed one between the end hits:\n");
  ctrlPar.print("params");
  ctrlPull.print("|d|/sigma", false);

  std::string outside;
  if (fOutcome < kMinAgreement)
    outside += " outcome";
  if (fValidKind < kMinAgreement)
    outside += " validity/kind";
  if (!fitPar.inGate())
    outside += " params";
  if (!fitErr.inGate())
    outside += " errors";
  if (!fitChi2.inGate())
    outside += " chi2";
  // every combination MkFitCore made is made on the device too
  if (nSmooth == 0 || smOk != nSmooth || !smPull.inGate() || !smErr.inGate())
    outside += " smoother";
  // the sample must exercise the combination, both end hits and the refits after outlier removal
  if (kinds[0] == 0 || kinds[1] == 0 || kinds[2] == 0 || refitted == 0)
    outside += " coverage";
  if (ctrlPar.values.empty() || ctrlPar.inGate())
    outside += " negative-control-passes";
  if (hCounters.data()->nOverflow != 0 || hCounters.data()->nHitCountMismatch != 0)
    outside += " counters";
  std::printf("%s %s%s%s\n",
              outside.empty() ? "PASS" : "FAIL",
              EDM_STRINGIZE(ALPAKA_ACCELERATOR_NAMESPACE),
              outside.empty() ? "" : ": OUTSIDE THE GATE:",
              outside.c_str());
  return outside.empty() ? 0 : 3;
}
