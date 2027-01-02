#ifndef RecoTracker_MkFitAlpaka_src_alpaka_engine_EngineKernels_h
#define RecoTracker_MkFitAlpaka_src_alpaka_engine_EngineKernels_h

// Per-seed kernels of the candidate chain between the searches (MkFitCore run_OneIteration): filter_comb_cands with
// the repack and the backward-search gate.

#include <cstdint>

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/CandEngineTypes.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/CandSeedOps.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/CandsSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/CandTypes.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESView.h"
#include "RecoTracker/MkFitAlpaka/interface/math/HitConstants.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/cands/CandSeedOpsKernels.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/prop/PropagationFlags.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/prop/PropagationMPlex.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev {

  using namespace ::mkfitdev;

  constexpr uint32_t kEngineBlock = 128;  // block size of the chain kernels

  // filter_comb_cands per seed, in place: a failing seed (also one without candidates) keeps its row, emptied for every
  // later kernel. With the backward-search gate on, a best candidate below it is replaced by its pre-search state.
  class KernelEngineFilter {
  public:
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  SeedCandsSoA::View seeds,
                                  CandSlotsSoA::View slots,
                                  CandHotsSoA::View hots,
                                  bool bkwRep,
                                  int minHitsQF,
                                  ::mkfitdev::BkwSearchGate gate,
                                  int nSeeds,
                                  const int32_t* nDev) const {
      nSeeds = engineRows(nSeeds, nDev);
      const bool bkwGate = bkwRep && gate.minPixelLayers > 0;  // cands_in_backward_rep() && hasBkwSearchGate()
      for (int32_t s : cms::alpakatools::uniform_elements(acc, nSeeds)) {
        if (seeds.nCands(s) <= 0 || (seeds.overflowBits(s) & kOverflowHotsBit)) {
          dropSeed(seeds, s);
          continue;
        }
        SeedCandsRef ref = makeSeedRef(seeds, slots, hots, s);
        bool passed;
        if (bkwGate) {
          const SeedBkwSearchGate seedGate{
              &seeds.preBkwBook(s), &seeds.preBkwState(s), seeds.bkwMinPixLayers(s), gate.pixelLayers};
          passed = filterSeedCands(ref, bkwRep, true, minHitsQF, &seedGate);
        } else {
          passed = filterSeedCands(ref, bkwRep, true, minHitsQF);
        }
        if (!passed)
          dropSeed(seeds, s);
      }
    }

  private:
    // the state of a row that holds no seed; failed and filtered-out seeds look the same from here on
    ALPAKA_FN_ACC static void dropSeed(SeedCandsSoA::View seeds, int s) {
      seeds.nCands(s) = 0;
      seeds.state(s) = kFinished;
      seeds.bestShortValid(s) = 0;
      seeds.overflowBits(s) = 0;
    }
  };

  // endBkwSearch: MkFitCore only clears EventOfCombCandidates::m_cands_in_backward_rep (a host-side flag here).

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev

#endif
