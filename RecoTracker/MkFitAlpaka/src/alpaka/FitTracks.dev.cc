// Device mkFit final fit: kernel instantiation and launch. See src/alpaka/fit/FitKernels.h.

#include <cstdint>
#include <optional>
#include <type_traits>

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "RecoTracker/MkFitAlpaka/interface/fit/CpeGeneric.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/HitSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/matriplex/MatriplexBackend.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackHitStatesSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackSoA.h"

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
                   ::mkfitdev::TrackHitStates* hitStates,
                   FitOptions const& options) {
    if (nTracks <= 0)
      return;
    const int stride = nTracks;
    const auto nHitSlots = static_cast<uint32_t>(stride) * ::mkfitdev::kMaxTrkHits;
    auto key = make_device_buffer<float[]>(queue, nHitSlots);
    auto chi2f = make_device_buffer<float[]>(queue, nHitSlots);
    auto chi2b = make_device_buffer<float[]>(queue, nHitSlots);
    auto order = make_device_buffer<int16_t[]>(queue, nHitSlots);
    auto meta = make_device_buffer<int32_t[]>(queue, 3 * stride);
    FitScratch sc{key.data(), chi2f.data(), chi2b.data(), order.data(), meta.data(), stride, hitStates};
    // the outlier test: the combined chi2 per backward step and the forward predicted local states (capacity x
    // kMaxTrkHits slots of kLocalStateFloats)
    std::optional<cms::alpakatools::device_buffer<Device, float[]>> chi2c, fwdPred;
    if (options.estimateCut > 0.f) {
      chi2c.emplace(make_device_buffer<float[]>(queue, nHitSlots));
      fwdPred.emplace(make_device_buffer<float[]>(queue, nHitSlots * kLocalStateFloats));
      sc.chi2c = chi2c->data();
      sc.fwdPred = fwdPred->data();
      sc.nStrided = static_cast<int>(nHitSlots);
      sc.estimateCut = options.estimateCut;
      sc.maxOutliers = options.maxOutliers;
      sc.maxFraction = options.maxFraction;
    }
    const FitHitAccess ha{es, hits, nPixel, cpe, clusters};
    if constexpr (kNN == 1) {
      // GPU: one thread per track, the fit split into stage kernels
      constexpr uint32_t kThreads = 64;
      const uint32_t blocks = divide_up_by(static_cast<uint32_t>(nTracks), kThreads);
      const auto wd = make_workdiv<Acc1D>(blocks, kThreads);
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
    } else {
      // CPU backends only: else the GPU library compiles the never-launched KernelFinalFitGrouped<1>.
#if !(defined(ALPAKA_ACC_GPU_CUDA_ENABLED) || defined(ALPAKA_ACC_GPU_HIP_ENABLED))
      // CPU: MkFitCore grouping by the number of hits with index >= 0 into kNN-wide Matriplex groups
      const int maxGroups = nTracks / kNN + kMaxGroupKey + 2;
      auto perm = make_device_buffer<int32_t[]>(queue, nTracks);
      auto gStart = make_device_buffer<int32_t[]>(queue, maxGroups);
      auto gCount = make_device_buffer<int32_t[]>(queue, maxGroups);
      auto nGroups = make_device_buffer<int32_t>(queue);
      FitGroups groups{perm.data(), gStart.data(), gCount.data(), nGroups.data()};
      alpaka::exec<Acc1D>(
          queue, make_workdiv<Acc1D>(1, 1), KernelGroupTracks<kNN>{}, tracks, nTracks, nTracksDev, groups);
      constexpr uint32_t kElements = 16;
      const uint32_t blocks = divide_up_by(static_cast<uint32_t>(maxGroups), kElements);
      auto grouped = [&](auto cpeTag, auto statesTag) {
        constexpr bool kCpe = decltype(cpeTag)::value;
        constexpr bool kStates = decltype(statesTag)::value;
        alpaka::exec<Acc1D>(queue,
                            make_workdiv<Acc1D>(blocks, kElements),
                            KernelFinalFitGrouped<kNN, kCpe, kStates>{},
                            ha,
                            tracks,
                            maxGroups,
                            groups,
                            sc,
                            counters);
      };
      withSwitches(useCpe, hitStates != nullptr, grouped);
#endif
    }
    // the scratch buffers are queue-ordered (caching allocator): freed after the kernel completes
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::fit
