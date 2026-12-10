#ifndef RecoTracker_MkFitAlpaka_src_alpaka_engine_FitHandoff_h
#define RecoTracker_MkFitAlpaka_src_alpaka_engine_FitHandoff_h

// Device handoff building -> final fit: MkFitFitProducer's candCutSel as an order-preserving compaction, and the legacy
// pixel clusters' CPE inputs rebuilt exactly from the digis (the host maps each row to its SoA cluster: refs).

#include <cstdint>

#include "DataFormats/SiPixelClusterSoA/interface/SiPixelClustersSoA.h"
#include "DataFormats/SiPixelDigiSoA/interface/SiPixelDigisSoA.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "RecoTracker/MkFitAlpaka/interface/fit/CpeGeneric.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackSoA.h"

namespace mkfitdev::handoff {

  // MkFitFitProducer candCutSel parameters (the menu module's values)
  struct CandCutSel {
    bool enabled = false;
    float minPt = 0.f;
    int minNHits = 0;
    float minPtRelaxed = 0.f;
    float minAbsEtaRelaxed = 0.f;
  };

  // per mkFit pixel row: SoA module index (-1: unknown module, no CPE) and SoA cluster id inside the module
  struct ClusterRef {
    int32_t module;
    int32_t clusterInModule;
  };

  // overflow / consistency counters of buildClusterCpe (device, zeroed by the caller)
  struct ClusterCpeCounters {
    int32_t nClusterOverflow;  // digi whose SoA cluster index is beyond the cluster capacity
    int32_t nRefOutOfRange;    // mkFit row whose (module, cluster) does not name a SoA cluster
  };

}  // namespace mkfitdev::handoff

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::handoff {

  using ::mkfitdev::handoff::CandCutSel;

  // `in`: building output with a device row count; `capacity`: in's (host value), out's at least. Writes out rows
  // [0, kept), out.nTracks() = kept and the overflow scalars copied from `in`. Asynchronous in `queue`.
  void selectFitInput(Queue& queue,
                      ::mkfitdev::TrackSoAConstView in,
                      int capacity,
                      CandCutSel const& sel,
                      ::mkfitdev::TrackSoAView out);

  // ClusterCpe of pixel rows [0, nRows) from digis [0, nDigis) and clusters (nClusters = per-cluster scratch capacity);
  // `refs`, `out` [nRows] and the zeroed `counters` are device memory. Asynchronous in `queue`.
  void buildClusterCpe(Queue& queue,
                       SiPixelDigisSoAConstView digis,
                       uint32_t nDigis,
                       SiPixelClustersSoAConstView clusters,
                       uint32_t nClusters,
                       const ::mkfitdev::handoff::ClusterRef* refs,
                       uint32_t nRows,
                       ::mkfitdev::cpe::ClusterCpe* out,
                       ::mkfitdev::handoff::ClusterCpeCounters* counters);

  // refs [nRows] (device memory) of the mkFit pixel rows in pixel rechit SoA order (the EventOfHits' pixelRowsFromSoA):
  // row j -> (detectorIndex[j], j - moduleStart[detectorIndex[j]]), no host input; detectorIndex [nRows] and
  // moduleStart [modules + 1] are the pixel rechit SoA columns (device memory). Asynchronous in `queue`.
  void buildClusterRefsFromHits(Queue& queue,
                                const uint16_t* detectorIndex,
                                const uint32_t* moduleStart,
                                uint32_t nRows,
                                ::mkfitdev::handoff::ClusterRef* refs);

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::handoff

#endif
