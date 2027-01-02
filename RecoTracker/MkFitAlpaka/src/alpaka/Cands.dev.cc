// The one TU of the candidate-chain kernels (entry points: interface/cands/alpaka/CandsEngine.h). A kernel class is
// launched from one TU only (two fail the CUDA device link); device functions may be shared.
#include <cstdint>
#include <cstdlib>

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/prefixScan.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/alpaka/CandsDeviceCollection.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/alpaka/CandsEngine.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/CandEngineTypes.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/CandSeedOps.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/CandsSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/CandTypes.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESConfig.h"
#include "RecoTracker/MkFitAlpaka/interface/matriplex/MatriplexBackend.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/cands/CandSeedOpsKernels.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/engine/EngineKernels.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev {

  namespace {
    // Thread-per-seed kernels (filter, compactify, skipped regions): one serial,
    // latency-bound loop per thread; small blocks spread the few seed threads over more SMs (GPU backends only).
    constexpr uint32_t kEngineSeedBlock = (kNN == 1) ? 32 : kEngineBlock;
    auto workDivForSeeds(int nSeeds) {
      const uint32_t blocks = cms::alpakatools::divide_up_by(nSeeds > 0 ? nSeeds : 1, int(kEngineSeedBlock));
      return cms::alpakatools::make_workdiv<Acc1D>(blocks, kEngineSeedBlock);
    }

    // MkBuilder::skipBkwSearchRegion: the seeds of a region without a backward-search plan get their pre-search holes
    // back, which a searched region adds in its final sort.
    class KernelEngineSkipBkwSearchRegion {
    public:
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    SeedCandsSoA::View seeds,
                                    CandSlotsSoA::View slots,
                                    CandHotsSoA::View hots,
                                    ::mkfitdev::EngineRegionPlans plans,
                                    int nSeeds,
                                    const int32_t* nDev) const {
        nSeeds = engineRows(nSeeds, nDev);
        for (int32_t s : cms::alpakatools::uniform_elements(acc, nSeeds)) {
          if (plans.hasPlan[seeds.region(s)])
            continue;
          SeedCandsRef ref = makeSeedRef(seeds, slots, hots, s);
          addPreBkwSearchHoles(ref);
        }
      }
    };

    class KernelEngineCompactifyBeginBkw {
    public:
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    SeedCandsSoA::View seeds,
                                    CandSlotsSoA::View slots,
                                    CandHotsSoA::View hots,
                                    bool doCompactify,
                                    bool doBeginBkw,
                                    ::mkfitdev::BkwSearchGate gate,
                                    int nSeeds,
                                    const int32_t* nDev) const {
        nSeeds = engineRows(nSeeds, nDev);
        const bool doGate = doBeginBkw && gate.minPixelLayers > 0;
        for (int32_t s : cms::alpakatools::uniform_elements(acc, nSeeds)) {
          if (seeds.nCands(s) <= 0)
            continue;
          const uint32_t ovf0 = seeds.overflowBits(s);
          SeedCandsRef ref = makeSeedRef(seeds, slots, hots, s);
          if (doCompactify)
            compactifyHitStorageForBestCand(ref);
          // EventOfCombCandidates::beginBkwSearch: gate threshold from |d0| of the front candidate and the
          // pre-search candidate, then CombCandidate::beginBkwSearch
          if (doGate) {
            const float d0 = d0BeamSpot(ref.states[0], gate.bsX, gate.bsY);
            seeds.bkwMinPixLayers(s) = std::abs(d0) < gate.promptMaxD0 ? 1 : gate.minPixelLayers;
            // Taken before CombCandidate::beginBkwSearch(): a complete forward track, hole counts and score included.
            seeds.preBkwBook(s) = ref.cands[0];
            seeds.preBkwState(s) = ref.states[0];
          }
          if (doBeginBkw)
            beginBkwSearch(ref);
          failSeedOnHotOverflow(acc, seeds, s, ovf0);
        }
      }
    };
  }  // namespace

  EngineBuffers::EngineBuffers(Queue& queue, int maxSeeds_, ::mkfitdev::HotPoolLayout const& hotPool_)
      : maxSeeds(maxSeeds_),
        hotPool(hotPool_),
        seeds(queue, maxSeeds_),
        slots(queue, maxSeeds_ * kSlotsPerSeed),
        hots(queue, ::mkfitdev::hotPoolRows(maxSeeds_, hotPool_)) {
    auto seedsBuf = seeds.buffer();
    alpaka::memset(queue, seedsBuf, 0);
  }

  void engineSkipBkwSearchRegions(
      Queue& queue, EngineBuffers& bufs, const ::mkfitdev::EngineRegionPlans& plans, int nRegions, int nSeeds) {
    bool allPlanned = true;
    for (int r = 0; r < nRegions && r < ::mkfitdev::es::kMaxRegions; ++r)
      allPlanned = allPlanned && plans.hasPlan[r];
    if (allPlanned || nSeeds <= 0)
      return;
    alpaka::exec<Acc1D>(queue,
                        workDivForSeeds(nSeeds),
                        KernelEngineSkipBkwSearchRegion{},
                        bufs.seeds.view(),
                        bufs.slots.view(),
                        bufs.hots.view(),
                        plans,
                        nSeeds,
                        bufs.nRowsDev);
  }

  void engineFilterAsync(Queue& queue,
                         EngineBuffers& bufs,
                         bool bkwRep,
                         int minHitsQF,
                         int nSeeds,
                         ::mkfitdev::BkwSearchGate const& gate) {
    if (nSeeds <= 0)
      return;
    alpaka::exec<Acc1D>(queue,
                        workDivForSeeds(nSeeds),
                        KernelEngineFilter{},
                        bufs.seeds.view(),
                        bufs.slots.view(),
                        bufs.hots.view(),
                        bkwRep,
                        minHitsQF,
                        gate,
                        nSeeds,
                        bufs.nRowsDev);
  }

  void engineCompactifyBeginBkw(Queue& queue,
                                EngineBuffers& bufs,
                                bool doCompactify,
                                bool doBeginBkw,
                                int nSeeds,
                                ::mkfitdev::BkwSearchGate const& gate) {
    if (nSeeds <= 0)
      return;
    alpaka::exec<Acc1D>(queue,
                        workDivForSeeds(nSeeds),
                        KernelEngineCompactifyBeginBkw{},
                        bufs.seeds.view(),
                        bufs.slots.view(),
                        bufs.hots.view(),
                        doCompactify,
                        doBeginBkw,
                        gate,
                        nSeeds,
                        bufs.nRowsDev);
  }

  void engineRunChainAsync(Queue& queue,
                           EngineBuffers& bufs,
                           const EngineSearchFn& searchFwd,
                           const EngineSearchFn& searchBkw,
                           const EngineBackwardFitFn& backwardFit,
                           int minHitsQFPre,
                           int minHitsQFPost,
                           int capacity,
                           const ::mkfitdev::BkwSearchGate& gate) {
    // forward search (rows [0, *bufs.nRowsDev))
    searchFwd(queue, bufs, true, capacity);
    // pre-filter (params_cur() = forward params: qfilter_n_hits_pixseed && nan_n_silly), in place
    engineFilterAsync(queue, bufs, false, minHitsQFPre, capacity);
    // compactify (backward_drop_seed_hits = false: SupportedConfig), backward fit (identity when empty), beginBkwSearch
    engineCompactifyBeginBkw(queue, bufs, true, false, capacity, gate);
    // rows without candidates (failed seeds, rows past *bufs.nRowsDev) are skipped
    if (backwardFit)
      backwardFit(queue, bufs, capacity);
    engineCompactifyBeginBkw(queue, bufs, false, true, capacity, gate);
    // backward search
    searchBkw(queue, bufs, false, capacity);
    // post-filter (backward params) with the ONE repack and the backward-search gate, in place
    engineFilterAsync(queue, bufs, true, minHitsQFPost, capacity, gate);
    // endBkwSearch: host-side flag only
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev
