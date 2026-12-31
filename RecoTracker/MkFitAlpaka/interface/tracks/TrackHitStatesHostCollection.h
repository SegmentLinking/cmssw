#ifndef RecoTracker_MkFitAlpaka_interface_tracks_TrackHitStatesHostCollection_h
#define RecoTracker_MkFitAlpaka_interface_tracks_TrackHitStatesHostCollection_h

#include "DataFormats/Portable/interface/PortableHostCollection.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackHitStatesSoA.h"

namespace mkfitdev {
  using TrackHitStatesHostCollection = PortableHostCollection<TrackHitStatesSoA>;
}  // namespace mkfitdev

#endif
