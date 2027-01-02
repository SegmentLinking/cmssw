#ifndef RecoTracker_MkFitAlpaka_interface_alpaka_tracks_TrackHitStatesDeviceCollection_h
#define RecoTracker_MkFitAlpaka_interface_alpaka_tracks_TrackHitStatesDeviceCollection_h

#include "DataFormats/Portable/interface/alpaka/PortableCollection.h"
#include "HeterogeneousCore/AlpakaInterface/interface/AssertDeviceMatchesHostCollection.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackHitStatesHostCollection.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackHitStatesSoA.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev {
  using ::mkfitdev::TrackHitStatesSoA;
  using TrackHitStatesDeviceCollection = PortableCollection<TrackHitStatesSoA>;
}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev

ASSERT_DEVICE_MATCHES_HOST_COLLECTION(mkfitdev::TrackHitStatesDeviceCollection,
                                      ::mkfitdev::TrackHitStatesHostCollection);

#endif
