#ifndef RecoTracker_MkFitAlpaka_interface_alpaka_EventOfHitsProduct_h
#define RecoTracker_MkFitAlpaka_interface_alpaka_EventOfHitsProduct_h

// Event product "device EventOfHits" (device side, see interface/EventOfHitsProduct.h).

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "RecoTracker/MkFitAlpaka/interface/EventOfHitsProduct.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev {
  using EventOfHitsDeviceCollection = ::mkfitdev::EventOfHits<Device>;
}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev

#endif
