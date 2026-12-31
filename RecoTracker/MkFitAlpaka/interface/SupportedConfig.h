#ifndef RecoTracker_MkFitAlpaka_interface_SupportedConfig_h
#define RecoTracker_MkFitAlpaka_interface_SupportedConfig_h

// The configuration envelope the device chain is validated for (the Phase-2 HLT LST step): outside it the device would
// run different code silently, so every entry point checks it and throws. Widen the check with the ported path.

#include <string>

#include "RecoTracker/MkFitAlpaka/interface/es/ESConfig.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESLayouts.h"

namespace mkfitdev {

  // The MkFitProducer parameters (hltInitialStepTrackCandidatesMkFit) the device build depends on.
  // Defaults = the HLT_75e33 values.
  struct BuildModuleConfig {
    std::string clustersToSkip;  // InputTag label; the device has no hit mask (m_iteration_hit_mask)
    // "v2p2" (MkFinderV2p2); MkFitProducer's cloneEngine, bestHit and standard are not ported
    std::string buildingRoutine = "v2p2";
    bool seedCleaning = true;         // runs the IterationConfig seed cleaner if one is set (none ported)
    bool removeDuplicates = true;     // runs the IterationConfig duplicate cleaner if one is set
    bool backwardFitInCMSSW = false;  // the device runs mkFit's backward fit + backward search
    // host seeds with the IterationConfig given: its seed cleaner and seed-hit sorting run on the host before the upload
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
