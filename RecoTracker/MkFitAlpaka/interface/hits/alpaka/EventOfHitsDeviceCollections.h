#ifndef RecoTracker_MkFitAlpaka_interface_hits_alpaka_EventOfHitsDeviceCollections_h
#define RecoTracker_MkFitAlpaka_interface_hits_alpaka_EventOfHitsDeviceCollections_h

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/EventOfHitsSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/HitSoA.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev {

  // Views of the four tables of the device EventOfHits, equivalent to MkFitCore's LayerOfHits: input hits (pixel then
  // strip wrapper), per-layer axes, the binned hits in MkFitCore's internal order, and the bin table with dead flags.
  struct EventOfHitsViews {
    ::mkfitdev::HitSoA::View hits;
    ::mkfitdev::LayerSoA::View layers;
    ::mkfitdev::BinnedHitSoA::View binnedHits;
    ::mkfitdev::BinSoA::View bins;
  };
}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev

#endif
