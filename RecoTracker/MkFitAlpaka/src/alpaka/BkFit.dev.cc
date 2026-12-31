// Component "bkfit": the only translation unit that instantiates the backward-fit kernels (src/alpaka/bkfit/*.h).
// Exported entry points: src/alpaka/bkfit/BkFitLaunch.h.
#include <cstdint>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/CandEngineTypes.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/CandsSoA.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/bkfit/BkFitKernel.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/bkfit/BkFitLaunch.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/bkfit/BkFitTypes.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/prop/PropagationFlags.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev {

  void backwardFitV2p2(Queue& queue,
                       ::mkfitdev::SeedCandsSoA::ConstView seeds,
                       ::mkfitdev::CandSlotsSoA::View slots,
                       ::mkfitdev::CandHotsSoA::View hots,
                       ::mkfitdev::EngineHitInputs const& hits,
                       ::mkfitdev::prop::PropagationFlags const& pflags,
                       int nSeeds,
                       const int32_t* keptRows,
                       ::mkfitdev::bkfit::OutlierParams const& outliers) {
    BkFitCandsIO io{seeds, slots, hots, hits};
    launchBkFit(queue, io, nSeeds, keptRows, pflags, outliers);
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev
