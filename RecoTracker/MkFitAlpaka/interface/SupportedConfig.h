#ifndef RecoTracker_MkFitAlpaka_interface_SupportedConfig_h
#define RecoTracker_MkFitAlpaka_interface_SupportedConfig_h

// The configuration envelope the device chain is validated for (the Phase-2 LST step, HLT and offline): outside it the
// device would run different code silently, so every entry point checks it and throws. Widen the check with the ported path.

#include "RecoTracker/MkFitAlpaka/interface/es/ESConfig.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESLayouts.h"

namespace mkfitdev {

  // The parameters of the build module that depend on the iteration config
  struct BuildModuleConfig {
    bool seedCleaning = true;      // runs the IterationConfig seed cleaner if one is set (none ported)
    bool removeDuplicates = true;  // runs the IterationConfig duplicate cleaner if one is set
    // iterationConfig given: its seed cleaner and seed-hit sorting run on the host before the upload
    bool hostSeedPreparation = false;
  };

  // ES level. layers = the ES layer table (host view), for has_charge.
  void checkSupportedConfig(ESConfig const& cfg, LayerInfoSoA::ConstView layers, int nLayers);
  // Build module: the ES-level checks plus the module parameters.
  void checkSupportedBuildConfig(ESConfig const& cfg, BuildModuleConfig const& moduleCfg);
  // Fit module (MkFitFitProducer path): the ES-level items the fit depends on.
  void checkSupportedFitConfig(ESConfig const& cfg);

}  // namespace mkfitdev

#endif
