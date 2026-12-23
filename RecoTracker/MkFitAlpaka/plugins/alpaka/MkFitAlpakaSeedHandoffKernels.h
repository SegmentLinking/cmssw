#ifndef RecoTracker_MkFitAlpaka_plugins_alpaka_MkFitAlpakaSeedHandoffKernels_h
#define RecoTracker_MkFitAlpaka_plugins_alpaka_MkFitAlpakaSeedHandoffKernels_h

// The device seed hand-off: LST track candidates -> mkFit seed rows (TrackSoA as the carrier) with the per-TC body of
// LSTOutputConverter; rows whose state needs CMSSW host objects (placeholder states; with the legacy pixel tracks also
// the dropOTHitsPurePLS creator refit) go to the host. Without the legacy pixel tracks (deviceRefit) the creator refit
// of a dropOTHitsPurePLS pLS is left to the build module's LST seed fit (the device creator emulation, with its pixel
// seed as the fallback when the fit fails, as LSTOutputConverter).

#include <cstdint>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "RecoTracker/LSTCore/interface/TrackCandidatesSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/StatusProduct.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/HitSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/seeds/SeedSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackSoA.h"

namespace mkfitdev::handoff {

  // what the hand-off reads of a module (LSTOutputConverter's hitLess key, its T5 / T4 selections), by (mkFit layer,
  // short id in layer) = layerBase[layer] + detIDinLayer
  struct DetInfo {
    float sortKey;  // |surface().localZ(origin)|: the distance of the sensor plane from the origin
    int16_t sub;    // GeomDetEnumerators::SubDetector
    int8_t isOT;    // GeomDetEnumerators::isOuterTracker
    int8_t type;    // 1 Ph2PSP, 2 Ph2PSS, 0 other
    int8_t barrel;  // GeomDetEnumerators::isBarrel
    int8_t slot;    // OT: the LST logical layer of the module (barrel layer 1-6, endcap 6 + disk); 0 otherwise
    int16_t pad;
    uint32_t stack;  // OT: TrackerTopology::stack (the module of the sensor); 0 otherwise
  };
  constexpr int kOTSlots = 12;  // LST logical layers (index 0 unused)
  // hits per logical layer in the per-thread lists (pixel-track OT hits + LST hits; more: error row)
  constexpr int kSlotCapacity = 4;

  enum RowKind : int8_t {
    kSkip = 0,          // no seed (a T5 / T4 without a selected hit, a pixel seed index beyond the pixel tracks)
    kDevice = 1,        // complete on the device
    kHostRefit = 2,     // pLS with dropOTHitsPurePLS: the creator refit on the IT hits (host)
    kHostPixState = 3,  // placeholder state on a pixel-track hit (no device pixel state: charge 0; or a light seed)
    kHostOTState = 4,   // light seed with an OT last hit: placeholder state through the OT CPE (host)
    kError = 5          // no pixel seed list, a hit without an mkFit row or layer, a list overflow (counted, no seed)
  };

  // per TC row, copied to the host
  struct RowInfo {
    int32_t pixTrack;  // pixelTrackOfSeed of the seed (-1: none)
    int16_t nTot;      // hits before the SeedSoA cap (kMaxSeedHits)
    int8_t kind;       // RowKind
  };

  // host requests (capacity maxHostRequests, overflow counted); slots taken with an atomic counter, each entry carries
  // its TC row
  constexpr int kReqHits = 8;  // the IT hits of a refitted pLS: maxITHitsToDropOTHitsPurePLS may not exceed it
  struct HostReq {
    int32_t tc;    // TC row
    int32_t e;     // pixel track (or -1)
    int32_t kind;  // RowKind
    int32_t nHot;  // hits below (refit: the IT hits in list order; state rows: the last hit)
    ::mkfitdev::HitOnTrack hot[kReqHits];
    // state rows: the last hit's det table index (layerBase[layer] + detIDinLayer) and its EventOfHits global position,
    // for the pixel placeholder state without the legacy pixel tracks
    int32_t det;
    float pos[3];
  };

  struct HandoffConfig {
    int32_t nPixTracks;        // pixel tracks of the event (pixelSeedIndex range); < 0: states.nTracks()
    int32_t nStates;           // rows of the pixelSeedStates product
    int32_t nLayers;           // mkFit layers
    int32_t includeFourthHit;  // as SeedGeneratorFromProtoTracksEDProducer
    int32_t dropOTHitsPurePLS;
    int32_t maxITHitsToDrop;
    int32_t maxHostRequests;  // capacity of the host request list
    int32_t deviceRefit;      // the dropOTHitsPurePLS creator refits by the build module's LST seed fit (no host refit)
  };

  // a state made on the host for output row `row`
  struct HostState {
    int32_t row;
    int16_t charge;
    float par[6];
    float err[21];
    int32_t nHot;  // > 0: these hits replace the row's (the IT hits of a refitted pLS)
    ::mkfitdev::HitOnTrack hot[kReqHits];
  };

  // per event, copied to the host
  struct HandoffCounts {
    int32_t nRequests;  // host requests, including the ones beyond the capacity
    int32_t nTC;        // track candidate rows read
  };

}  // namespace mkfitdev::handoff

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::handoff {

  using namespace ::mkfitdev::handoff;

  // one thread per TC row: its seed row in `rows` (uncompacted), info[r] and the host requests, from the TCs and the
  // pixel seed states and hit lists of `states` (and, with cfg.nPixTracks < 0, the pixel-track count in its nTracks);
  // request overflows and error rows go to `status`
  void launchHandoffRows(Queue& queue,
                         ::lst::TrackCandidatesBaseConst tcs,
                         uint32_t tcCapacity,
                         ::mkfitdev::TrackSoAConstView states,
                         ::mkfitdev::HitSoAConstView mk,
                         DetInfo const* dets,
                         int32_t const* layerBase,
                         int8_t const* layerIsPixel,
                         HandoffConfig cfg,
                         ::mkfitdev::TrackSoAView rows,
                         RowInfo* info,
                         HostReq* req,
                         HandoffCounts* counts,
                         ::mkfitdev::MkFitStatus* status);

  // compaction: rows[r] -> out[outIndex[r]] for outIndex >= 0 (label = output row), then the host-made states.
  void launchHandoffCompact(Queue& queue,
                            ::mkfitdev::TrackSoAConstView rows,
                            int32_t const* outIndex,
                            uint32_t nTC,
                            HostState const* hostStates,
                            int32_t nHostStates,
                            int32_t nOverflowHits,
                            int32_t nOut,
                            ::mkfitdev::TrackSoAView out);

  // build module (deviceSeeds): the hand-off seed rows (TrackSoA) -> the device seed table, as packSeeds of the host seeds
  void launchSeedsFromHandoff(
      Queue& queue, ::mkfitdev::TrackSoAConstView in, int32_t n, uint32_t status, ::mkfitdev::SeedSoAView seeds);

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::handoff

#endif
