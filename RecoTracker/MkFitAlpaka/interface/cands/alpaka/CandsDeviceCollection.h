#ifndef RecoTracker_MkFitAlpaka_interface_cands_alpaka_CandsDeviceCollection_h
#define RecoTracker_MkFitAlpaka_interface_cands_alpaka_CandsDeviceCollection_h

#include "DataFormats/Portable/interface/alpaka/PortableCollection.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/CandEngineTypes.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/CandsSoA.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev {
  using ::mkfitdev::CandHotsSoA;
  using ::mkfitdev::CandSlotsSoA;
  using ::mkfitdev::SeedCandsSoA;

  using SeedCandsDeviceCollection = PortableCollection<SeedCandsSoA>;
  using CandSlotsDeviceCollection = PortableCollection<CandSlotsSoA>;
  using CandHotsDeviceCollection = PortableCollection<CandHotsSoA>;
}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev

#endif
