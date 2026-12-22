#ifndef RecoTracker_MkFitAlpaka_interface_seeds_alpaka_SeedsPackDevice_h
#define RecoTracker_MkFitAlpaka_interface_seeds_alpaka_SeedsPackDevice_h

// HOST-ONLY (plugins; never from a .dev.cc): MkFitCore seeds -> device seed table for seeds::importSeeds; GPU backends
// pack into pinned host memory and enqueue one copy, kept alive by the queue-ordered caching allocator.

#include <span>
#include <type_traits>

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/Backend.h"
#include "RecoTracker/MkFitAlpaka/interface/seeds/alpaka/SeedsDeviceCollection.h"
#include "RecoTracker/MkFitAlpaka/interface/seeds/SeedsHostCollection.h"
#include "RecoTracker/MkFitAlpaka/interface/seeds/SeedsHostPack.h"
#include "RecoTracker/MkFitCore/interface/FunctionTypes.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::seeds {

  inline SeedsDeviceCollection packSeedsToDevice(Queue& queue,
                                                 mkfit::TrackVec const& in,
                                                 std::span<const ::mkfitdev::SeedTrackState> states) {
    const int nSeeds = in.size();
    SeedsDeviceCollection seedsDevice(queue, nSeeds);
    if constexpr (kCpuBackend) {
      ::mkfitdev::packSeeds(in, states, seedsDevice.view());
    } else {
      ::mkfitdev::SeedsHostCollection seedsHost(queue, nSeeds);
      ::mkfitdev::packSeeds(in, states, seedsHost.view());
      alpaka::memcpy(queue, seedsDevice.buffer(), seedsHost.buffer());
    }
    return seedsDevice;
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::seeds

#endif
