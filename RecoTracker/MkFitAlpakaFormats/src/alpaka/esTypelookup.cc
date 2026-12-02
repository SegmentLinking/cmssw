// The type lookup of MkFitAlpaka's device ES product (mkfitdev::ESData<Device>; the host one: src/esTypelookup.cc), here
// in the library without device code: modules of other packages (the mkFit seeder) consume it without linking
// RecoTracker/MkFitAlpaka's device code
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/typelookup.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESData.h"

TYPELOOKUP_ALPAKA_TEMPLATED_DATA_REG(mkfitdev::ESData);
