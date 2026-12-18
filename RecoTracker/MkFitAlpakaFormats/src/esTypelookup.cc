// The type lookup of MkFitAlpaka's host ES product (mkfitdev::ESData<DevHost>, also the device product of the host
// backends; the other backends' one is in src/alpaka/esTypelookup.cc), here in the libraries without device code:
// modules of other packages (the mkFit seeder) consume it without linking RecoTracker/MkFitAlpaka's device code
#include "FWCore/Utilities/interface/typelookup.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESData.h"

TYPELOOKUP_DATA_REG(mkfitdev::ESData<alpaka_common::DevHost>);
