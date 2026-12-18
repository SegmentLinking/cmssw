// Device mkFit final fit: kernel instantiation and launch. See src/alpaka/fit/FitKernels.h.

#include <cstdint>
#include <type_traits>

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "RecoTracker/MkFitAlpaka/interface/fit/CpeGeneric.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/HitSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackHitStatesSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackSoA.h"

#include "RecoTracker/MkFitAlpaka/src/alpaka/RowBatches.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/fit/FitKernels.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/fit/FitTracks.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::fit {

  using namespace cms::alpakatools;

  namespace {
    // the kernels' compile-time switches from the launch arguments: kCpe = useCpe, kStates = per-hit states stored
    template <typename F>
    void withSwitches(bool useCpe, bool states, F&& launch) {
      auto cpe = [&](auto statesTag) {
        if (useCpe)
          launch(std::true_type{}, statesTag);
        else
          launch(std::false_type{}, statesTag);
      };
      if (states)
        cpe(std::true_type{});
      else
        cpe(std::false_type{});
    }
  }  // namespace

  void runFinalFit(Queue& queue,
                   ESView const& es,
                   ::mkfitdev::HitSoAConstView hits,
                   uint32_t nPixel,
                   ::mkfitdev::TrackSoAView tracks,
                   int nTracks,
                   FitCounters* counters,
                   bool useCpe,
                   ::mkfitdev::cpe::CpeTables cpe,
                   const ::mkfitdev::cpe::ClusterCpe* clusters,
                   const int32_t* nTracksDev,
                   ::mkfitdev::TrackHitStates* hitStates) {
    if (nTracks <= 0)
      return;
    const int stride = nTracks;
    const auto nHitSlots = static_cast<uint32_t>(stride) * ::mkfitdev::kMaxTrkHits;
    auto key = make_device_buffer<float[]>(queue, nHitSlots);
    auto chi2f = make_device_buffer<float[]>(queue, nHitSlots);
    auto chi2b = make_device_buffer<float[]>(queue, nHitSlots);
    auto order = make_device_buffer<int16_t[]>(queue, nHitSlots);
    auto meta = make_device_buffer<int32_t[]>(queue, 2 * stride);
    const FitScratch sc{key.data(), chi2f.data(), chi2b.data(), order.data(), meta.data(), stride, hitStates};
    const FitHitAccess ha{es, hits, nPixel, cpe, clusters};
    // the fit split into stage kernels
    constexpr uint32_t kThreads = 64;
    const auto wd = rowBatchWorkDiv(nTracks, kThreads);
    auto stages = [&](auto cpeTag, auto statesTag) {
      constexpr bool kCpe = decltype(cpeTag)::value;
      constexpr bool kStates = decltype(statesTag)::value;
      alpaka::exec<Acc1D>(
          queue, wd, KernelFinalFitStage<0, kCpe, kStates>{}, ha, tracks, nTracks, nTracksDev, sc, counters);
      alpaka::exec<Acc1D>(
          queue, wd, KernelFinalFitStage<1, kCpe, kStates>{}, ha, tracks, nTracks, nTracksDev, sc, counters);
      alpaka::exec<Acc1D>(
          queue, wd, KernelFinalFitStage<2, kCpe, kStates>{}, ha, tracks, nTracks, nTracksDev, sc, counters);
      // the outlier rounds (MkBuilder::fittracks remap loop, until a round removes no hit): the first
      // kStagedOutlierRounds as stage kernels (removal, forward and backward refit), the rest in one tail kernel
      for (int round = 0; round < kStagedOutlierRounds; ++round) {
        alpaka::exec<Acc1D>(
            queue, wd, KernelFinalFitStage<3, kCpe, kStates>{}, ha, tracks, nTracks, nTracksDev, sc, counters, round);
        alpaka::exec<Acc1D>(
            queue, wd, KernelFinalFitStage<4, kCpe, kStates>{}, ha, tracks, nTracks, nTracksDev, sc, counters, round);
        alpaka::exec<Acc1D>(
            queue, wd, KernelFinalFitStage<5, kCpe, kStates>{}, ha, tracks, nTracks, nTracksDev, sc, counters, round);
      }
      alpaka::exec<Acc1D>(
          queue, wd, KernelFinalFitTail<kCpe, kStates>{}, ha, tracks, nTracks, nTracksDev, sc, counters);
    };
    withSwitches(useCpe, hitStates != nullptr, stages);
    // the scratch buffers are queue-ordered (caching allocator): freed after the kernel completes
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::fit
