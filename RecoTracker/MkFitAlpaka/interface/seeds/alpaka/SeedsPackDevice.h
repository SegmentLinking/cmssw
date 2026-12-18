#ifndef RecoTracker_MkFitAlpaka_interface_seeds_alpaka_SeedsPackDevice_h
#define RecoTracker_MkFitAlpaka_interface_seeds_alpaka_SeedsPackDevice_h

// HOST-ONLY (plugins; never from a .dev.cc): MkFitCore seeds -> device seed table for seeds::importSeeds.

#include <span>
#include <utility>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/moveToDeviceAsync.h"
#include "RecoTracker/MkFitAlpaka/interface/seeds/alpaka/SeedsDeviceCollection.h"
#include "RecoTracker/MkFitAlpaka/interface/seeds/SeedsHostCollection.h"
#include "RecoTracker/MkFitAlpaka/interface/seeds/SeedsHostPack.h"
#include "RecoTracker/MkFitCore/interface/FunctionTypes.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::seeds {

  inline SeedsDeviceCollection packSeedsToDevice(Queue& queue,
                                                 mkfit::TrackVec const& in,
                                                 std::span<const ::mkfitdev::SeedTrackState> states) {
    ::mkfitdev::SeedsHostCollection seeds(queue, in.size());
    ::mkfitdev::packSeeds(in, states, seeds.view());
    return cms::alpakatools::moveToDeviceAsync(queue, std::move(seeds));
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::seeds

#endif
