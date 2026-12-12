#ifndef RecoTracker_MkFitAlpaka_interface_cands_CandsHostCollection_h
#define RecoTracker_MkFitAlpaka_interface_cands_CandsHostCollection_h

#include "DataFormats/Portable/interface/PortableHostCollection.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/CandEngineTypes.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/CandsSoA.h"

namespace mkfitdev {
  using SeedCandsHostCollection = PortableHostCollection<SeedCandsSoA>;
  using CandSlotsHostCollection = PortableHostCollection<CandSlotsSoA>;
  using CandHotsHostCollection = PortableHostCollection<CandHotsSoA>;
}  // namespace mkfitdev

#endif
