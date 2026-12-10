#ifndef RecoTracker_MkFitAlpaka_interface_v2p2_V2p2Plan_h
#define RecoTracker_MkFitAlpaka_interface_v2p2_V2p2Plan_h

// findTracksStandardv2p2's plans, regions in lock step (pickup P, direction w): at s * nRegions + r, layer / planIndex
// = plan[P + w * (s + 1)] / P + w * (s + 1), prevLayer = plan[P + w * s] (its end_layer() awakens), -1 past the end.
// One step more than makeEngineStepTables: the last step of every region only awakens (end_layer of the last entry).

#include <cstdint>
#include <vector>

#include "RecoTracker/MkFitAlpaka/interface/cands/CandEngineTypes.h"

namespace mkfitdev {

  struct V2p2StepTablesHost {
    EngineStepTablesHost steps;
    std::vector<int16_t> planIndex;
  };

  // The walk of SteeringParams::iterator (make_iterator(IT_FwdSearch / IT_BkwSearch), operator++) for every region. A
  // region without a backward-search plan (pickup -1) gets no step: findTracksStandardv2p2 skips it.
  inline V2p2StepTablesHost makeV2p2StepTables(const EnginePlan& plan, bool fwd) {
    V2p2StepTablesHost tables;
    EngineStepTablesHost& st = tables.steps;
    st.nRegions = int(plan.layers.size());
    st.plans = makeEngineRegionPlans(plan, fwd);
    const int dir = fwd ? 1 : -1;
    for (int region = 0; region < st.nRegions; ++region) {
      const int nLayers = int(plan.layers[region].size());
      const int pickup = fwd ? plan.fwdPickup[region] : plan.bkwPickup[region];
      if (pickup < 0 || pickup >= nLayers)
        continue;
      const int entries = fwd ? nLayers - 1 - pickup : pickup;
      st.nSteps = entries + 1 > st.nSteps ? entries + 1 : st.nSteps;
    }
    st.layer.assign(st.nSteps * st.nRegions, -1);
    st.prevLayer.assign(st.nSteps * st.nRegions, -1);
    tables.planIndex.assign(st.nSteps * st.nRegions, -1);
    for (int region = 0; region < st.nRegions; ++region) {
      const auto& pl = plan.layers[region];
      const int nLayers = int(pl.size());
      const int pickup = fwd ? plan.fwdPickup[region] : plan.bkwPickup[region];
      for (int step = 0; step < st.nSteps; ++step) {
        const int prev = pickup + dir * step;
        if (prev < 0 || prev >= nLayers)
          break;
        const int row = step * st.nRegions + region;
        st.prevLayer[row] = int16_t(pl[prev]);
        const int idx = prev + dir;
        if (idx >= 0 && idx < nLayers) {
          st.layer[row] = int16_t(pl[idx]);
          tables.planIndex[row] = int16_t(idx);
        }
      }
    }
    return tables;
  }

}  // namespace mkfitdev

#endif
