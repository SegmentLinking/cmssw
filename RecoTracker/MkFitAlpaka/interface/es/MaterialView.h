#ifndef RecoTracker_MkFitAlpaka_interface_es_MaterialView_h
#define RecoTracker_MkFitAlpaka_interface_es_MaterialView_h

#include "RecoTracker/MkFitAlpaka/interface/math/Config.h"

namespace mkfitdev {

  // Flat, device-usable view of mkfit::TrackerInfo's (z, r) material map: element (binZ, binR) at binZ * nBinsR + binR
  // and bins as TrackerInfo::mat_bin_z/r; out-of-range bins mean no material (prop::material_checked).
  struct MaterialView {
    const float* bbxi;
    const float* radl;
    int nBinsZ;
    int nBinsR;
    float facZ;
    float facR;
    // Parametrised field constants (runtime in MkFitCore, set by MkFitGeometryESProducer): bField = mag_* (building),
    // bFieldFit = mag_fit_* (final fit); here because every PropagationFlags carries this view instead of TrackerInfo.
    Config::BFieldParams bField;
    Config::BFieldParams bFieldFit{Config::mag_fit_c1, Config::mag_fit_b0, Config::mag_fit_b1, Config::mag_fit_a};
  };

}  // namespace mkfitdev

#endif
