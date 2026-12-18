#ifndef RecoTracker_MkFitAlpaka_interface_es_ESView_h
#define RecoTracker_MkFitAlpaka_interface_es_ESView_h

// Trivially copyable bundle of const views into the ES data of one memory space: pass it by value to kernels.
// Obtain it with mkfitdev::ESData<TDev>::view().

#include <cstdint>

#include <alpaka/alpaka.hpp>

#include "RecoTracker/MkFitAlpaka/interface/es/ESConfig.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESLayouts.h"
#include "RecoTracker/MkFitAlpaka/interface/es/MaterialView.h"

namespace mkfitdev {

  // mkfit::WithinSensitiveRegion_e / WSR_Result (same values)
  enum WithinSensitiveRegion : int { WSR_Undef = -1, WSR_Inside = 0, WSR_Edge, WSR_Outside, WSR_Failed };
  struct WSRResult {
    int wsr;
    bool in_gap;
  };

  struct ESView {
    LayerInfoSoA::ConstView layers;    // row = layer id
    ModuleInfoSoA::ConstView modules;  // row = layers[l].module_begin() + short id
    MaterialView material;             // TrackerInfo material map
    ESConfig const* config;            // iteration/steering/propagation config

    // Global module row of (layer, short id), as LayerInfo::module_info(sid).
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE int moduleRow(int layer, int sid) const {
      return layers[layer].module_begin() + sid;
    }
  };

}  // namespace mkfitdev

#endif
