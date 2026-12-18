#ifndef RecoTracker_MkFitAlpaka_interface_tracks_TrackHitStatesSoA_h
#define RecoTracker_MkFitAlpaka_interface_tracks_TrackHitStatesSoA_h

// Per-hit states of the device final fit (MkFitFitProducer storeHitStates): mkfit::HitStatesOnTracks with one row per
// TrackSoA row of the fit output and one mkfit::HitStateOnTrack per HitOnTrack position of that row's hit list.

#include "DataFormats/SoATemplate/interface/SoALayout.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackSoA.h"
#include "RecoTracker/MkFitCore/interface/HitStateOnTrack.h"

namespace mkfitdev {

  struct TrackHitStates {
    mkfit::HitStateOnTrack states[kMaxTrkHits];
  };

  GENERATE_SOA_LAYOUT(TrackHitStatesLayout, SOA_COLUMN(TrackHitStates, hitStates))

  using TrackHitStatesSoA = TrackHitStatesLayout<>;
  using TrackHitStatesSoAView = TrackHitStatesSoA::View;
  using TrackHitStatesSoAConstView = TrackHitStatesSoA::ConstView;

}  // namespace mkfitdev

#endif
