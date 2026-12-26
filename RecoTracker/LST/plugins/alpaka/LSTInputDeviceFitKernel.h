#ifndef RecoTracker_LST_plugins_alpaka_LSTInputDeviceFitKernel_h
#define RecoTracker_LST_plugins_alpaka_LSTInputDeviceFitKernel_h

#include <Eigen/Core>  // before the SoA headers with Eigen columns

#include <cstdint>

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "RecoTracker/LSTCore/interface/SeedStateSoA.h"
#include "RecoTracker/LSTCore/interface/alpaka/SeedStateFit.h"

#include "LSTInputDeviceKernels.h"
#include "LSTInputDeviceTrackFit.h"

// The fit kernel of the device LST input for one number of fitted hits; each compilation unit instantiates one size.
namespace ALPAKA_ACCELERATOR_NAMESPACE::lstInputDevice {

  // One thread per track of the list: the full fit of N hits, and the count of its rejections by reason. The scratch is
  // in block-shared memory, one lane per thread, interleaved so that consecutive threads access consecutive addresses
  // (on the CPU backends a block is one thread with one contiguous lane); this keeps the per-thread stack small.
  template <uint32_t N>
  struct FitTracksKernel {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  FitInput const* inputs,
                                  float bField,
                                  uint32_t list,
                                  uint32_t const* tracks,
                                  Counters* counters,
                                  FittedState* states) const {
      using ::ALPAKA_ACCELERATOR_NAMESPACE::lst::fitThreadsPerBlock;
      using ::ALPAKA_ACCELERATOR_NAMESPACE::lst::kFitSharedBytesCPU;
      using ::ALPAKA_ACCELERATOR_NAMESPACE::lst::kFitSharedBytesGPU;
      constexpr uint32_t kScratch = ::ALPAKA_ACCELERATOR_NAMESPACE::brokenline::kFitScratchDoubles<N>;
      constexpr uint32_t kSlots =
          cms::alpakatools::requires_single_thread_per_block_v<Acc1D> ? 1 : fitThreadsPerBlock<N>();
      static_assert(kSlots * kScratch * sizeof(double) <= kFitSharedBytesGPU &&
                        kSlots * kScratch * sizeof(double) <= kFitSharedBytesCPU,
                    "the fit scratches of a block must fit in its static shared memory on every backend (alpaka "
                    "checks the CPU capacity only with an assertion that a release build may compile out)");
      ALPAKA_ASSERT_ACC((alpaka::getWorkDiv<alpaka::Block, alpaka::Threads>(acc)[0u] <= kSlots));
      auto& scratch = alpaka::declareSharedVar<double[kSlots * kScratch], __COUNTER__>(acc);
      const uint32_t lane = alpaka::getIdx<alpaka::Block, alpaka::Threads>(acc)[0u];
      const uint32_t size = counters->listSize[list];
      for (uint32_t i : cms::alpakatools::uniform_elements(acc, size)) {
        const uint32_t track = tracks[i];
        FittedState& state = states[track];
        fitState<N, kSlots>(acc, &inputs[track].hits[0], bField, state, scratch, lane);
        uint32_t* counter = nullptr;
        switch (static_cast<::lst::SeedStateStatus>(state.status)) {
          case ::lst::SeedStateStatus::kNonFinite:
            counter = &counters->nNonFinite;
            break;
          case ::lst::SeedStateStatus::kChargeMismatch:
            counter = &counters->nChargeMismatch;
            break;
          case ::lst::SeedStateStatus::kNonPositiveVariance:
            counter = &counters->nNonPositiveVariance;
            break;
          default:
            break;
        }
        if (counter != nullptr)
          alpaka::atomicAdd(acc, counter, 1u, alpaka::hierarchy::Blocks{});
      }
    }
  };

  template <uint32_t N>
  void fitTracks(Queue& queue,
                 uint32_t nTracks,
                 FitInput const* inputs,
                 float bField,
                 uint32_t const* lists,
                 Counters* counters,
                 FittedState* states) {
    static_assert(nFitHits(N) == N, "a fit size");
    if (nTracks == 0)
      return;
    // The list sizes are known on the device only: the grid covers every track and the threads beyond the list return.
    constexpr uint32_t kThreads = ::ALPAKA_ACCELERATOR_NAMESPACE::lst::fitThreadsPerBlock<N>();
    constexpr uint32_t list = ::lstInputDevice::fitList(N);
    alpaka::exec<Acc1D>(
        queue,
        cms::alpakatools::make_workdiv<Acc1D>(cms::alpakatools::divide_up_by(nTracks, kThreads), kThreads),
        FitTracksKernel<N>{},
        inputs,
        bField,
        list,
        lists + list * nTracks,
        counters,
        states);
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lstInputDevice

#endif
