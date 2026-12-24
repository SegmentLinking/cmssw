#ifndef RecoTracker_MkFitAlpaka_interface_cands_alpaka_CandsEngine_h
#define RecoTracker_MkFitAlpaka_interface_cands_alpaka_CandsEngine_h

// Host entry points of the candidate chain, the searches supplied by the caller (EngineSearchFn); kernels in
// src/alpaka/engine/EngineKernels.h, all launched from src/alpaka/Cands.dev.cc. endBkwSearch is a host flag only.

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/CandEngineTypes.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/CandsSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/alpaka/CandsDeviceCollection.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESConfig.h"
#include "RecoTracker/MkFitAlpaka/interface/es/MaterialView.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackSoA.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev {

  // Device candidate storage for up to maxSeeds seeds, with the HoT pool of hotPool (CandsSoA.h).
  struct EngineBuffers {
    EngineBuffers(Queue& queue, int maxSeeds, ::mkfitdev::HotPoolLayout const& hotPool);
    int maxSeeds;
    ::mkfitdev::HotPoolLayout hotPool;
    SeedCandsDeviceCollection seeds;
    CandSlotsDeviceCollection slots;
    CandHotsDeviceCollection hots;
    // Device count of the seed rows in use: kernels launched with a capacity-sized grid
    // process rows [0, *nRowsDev). nullptr: the host count passed to each call.
    const int32_t* nRowsDev = nullptr;
    // CPU backends: the rows the pre-filter kept, then -1 (rowList; nullptr before it), read by the kernels that batch
    // several seeds (the backward fit), so that a batch holds the seeds MkFitCore batches.
    std::optional<cms::alpakatools::device_buffer<Device, int32_t[]>> keptRows;
    const int32_t* rowList = nullptr;
  };

  struct EngineStepTablesDevice {
    EngineStepTablesDevice(Queue& queue, const ::mkfitdev::EngineStepTablesHost& host);
    int nSteps, nRegions;
    cms::alpakatools::device_buffer<Device, int16_t[]> layer, prevLayer;
    ::mkfitdev::EngineRegionPlans plans;
    const int16_t* layerAt(int step) const { return layer.data() + step * nRegions; }
    const int16_t* prevLayerAt(int step) const { return prevLayer.data() + step * nRegions; }
  };

  // Propagation flags of the search: PropagationConfig finding_inter/intra_layer_pflags as the ES carries them and the
  // device material map.
  struct EnginePropConfig {
    ::mkfitdev::PropFlags interLayer;
    ::mkfitdev::PropFlags intraLayer;
    ::mkfitdev::MaterialView material;
  };

  // MkBuilder::skipBkwSearchRegion for every region of the backward search without a plan (nothing to launch when every
  // region has one): addPreBkwSearchHoles for its seeds.
  void engineSkipBkwSearchRegions(
      Queue& queue, EngineBuffers& bufs, const ::mkfitdev::EngineRegionPlans& plans, int nRegions, int nSeeds);

  // filter_comb_cands (attempt_all_cands) in place, sync-free: a failing seed's row is left without candidates
  // (Finished) and skipped downstream. With bkwRep, the repack and the gate run at most once per seed.
  void engineFilterAsync(Queue& queue,
                         EngineBuffers& bufs,
                         bool bkwRep,
                         int minHitsQF,
                         int nSeeds,
                         ::mkfitdev::BkwSearchGate const& gate = ::mkfitdev::BkwSearchGate{});

  // compactifyHitStorageForBestCand + beginBkwSearch per seed (with the gate on: its threshold and the pre-search
  // candidate, taken before CombCandidate::beginBkwSearch).
  void engineCompactifyBeginBkw(Queue& queue,
                                EngineBuffers& bufs,
                                bool doCompactify,
                                bool doBeginBkw,
                                int nSeeds,
                                ::mkfitdev::BkwSearchGate const& gate = ::mkfitdev::BkwSearchGate{});

  // Backward-fit hook. Identity when empty.
  using EngineBackwardFitFn = std::function<void(Queue&, EngineBuffers&, int nSeeds)>;

  // A whole search of run_OneIteration (the builder's FindTracks for one direction, its final sorting included), on
  // the seed rows [0, *bufs.nRowsDev) of bufs: v2p2Search (interface/v2p2/alpaka/V2p2Search.h).
  using EngineSearchFn = std::function<void(Queue&, EngineBuffers&, bool fwdSearch, int capacity)>;

  // The whole chain without host synchronization, in place on the rows [0, *bufs.nRowsDev) (failed seeds left without
  // candidates); minHitsQFPre / Post = params / backward_params minHitsQF. The post-filter is the only repack.
  void engineRunChainAsync(Queue& queue,
                           EngineBuffers& bufs,
                           const EngineSearchFn& searchFwd,
                           const EngineSearchFn& searchBkw,
                           const EngineBackwardFitFn& backwardFit,
                           int minHitsQFPre,
                           int minHitsQFPost,
                           int capacity,
                           const ::mkfitdev::BkwSearchGate& gate = ::mkfitdev::BkwSearchGate{});

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev

#endif
