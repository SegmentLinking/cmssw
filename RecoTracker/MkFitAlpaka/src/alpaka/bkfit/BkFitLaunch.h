#ifndef RecoTracker_MkFitAlpaka_src_alpaka_bkfit_BkFitLaunch_h
#define RecoTracker_MkFitAlpaka_src_alpaka_bkfit_BkFitLaunch_h

// Host entry points of the backward fit (MkBuilder::backwardFit, usePropToPlane, no PCA step), run between
// compactifyHitStorageForBestCand and beginBkwSearch; kernels: BkFitKernel.h, instantiated in BkFit.dev.cc only.

#include <cstdint>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/CandEngineTypes.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/CandsSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/alpaka/CandsEngine.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESConfig.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/bkfit/BkFitTypes.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/prop/PropagationFlags.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev {

  // Flags: prop::makePropagationFlags of backward_fit_pflags and the device material (src/alpaka/PropagationFlagsAdapter.h).

  // MkBuilder::fit_cands in place on the best cand of each seed in [0, nSeeds): chi2 = the backward-fit chi2 only, and
  // only outliers change the hits. keptRows (CPU backends): EngineBuffers::rowList, the batch order; unused on GPU.
  void backwardFitV2p2(Queue& queue,
                       ::mkfitdev::SeedCandsSoA::ConstView seeds,
                       ::mkfitdev::CandSlotsSoA::View slots,
                       ::mkfitdev::CandHotsSoA::View hots,
                       ::mkfitdev::EngineHitInputs const& hits,
                       ::mkfitdev::prop::PropagationFlags const& pflags,
                       int nSeeds,
                       const int32_t* keptRows,
                       ::mkfitdev::bkfit::OutlierParams const& outliers);

  // The v2p2 chain's backward-fit hook calling backwardFitV2p2 on its buffers.
  inline EngineBackwardFitFn makeV2p2BackwardFit(::mkfitdev::EngineHitInputs const& hits,
                                                 ::mkfitdev::prop::PropagationFlags const& pflags,
                                                 ::mkfitdev::bkfit::OutlierParams const& outliers = {}) {
    return [hits, pflags, outliers](Queue& queue, EngineBuffers& b, int nSeeds) {
      backwardFitV2p2(
          queue, b.seeds.const_view(), b.slots.view(), b.hots.view(), hits, pflags, nSeeds, b.rowList, outliers);
    };
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev

#endif
