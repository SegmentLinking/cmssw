#ifndef RecoTracker_MkFitAlpaka_src_alpaka_fit_FitTracks_h
#define RecoTracker_MkFitAlpaka_src_alpaka_fit_FitTracks_h

// Exported entry point of the device mkFit final fit (src/alpaka/FitTracks.dev.cc). Callers never instantiate the
// kernel themselves (one TU per component).

#include <cstdint>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESView.h"
#include "RecoTracker/MkFitAlpaka/interface/fit/CpeGeneric.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/HitSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackHitStatesSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackSoA.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::fit {

  using ::mkfitdev::ESView;

  // Device-side counters of one event (all int32; the caller zeroes them).
  struct FitCounters {
    int32_t nHitCountMismatch;  // nFoundHits != number of hits with index >= 0 (the fit uses the latter)
    int32_t nOverflow;          // more than kMaxTrkHits hits to order (never expected)
  };

  // Outlier rejection of the final fit (MkBuilder::fit_tracks after cms-sw#52751, MkFitFitProducer estimateCut /
  // maxNumberOfOutliers / maxFractionOutliers); estimateCut <= 0: off.
  struct FitOptions {
    float estimateCut = 0.f;
    int maxOutliers = 3;
    float maxFraction = 0.3f;
  };

  // Fits rows [0, nTracks) of `tracks` in place (MkBuilder::fittracks): outliers get Hit::fitOutlierIdx, failed fits
  // chi2 = -1. `hits`: pixel rows first, strips from nPixel; `counters`: zeroed device memory; useCpe needs `cpe`,
  // `clusters`. nTracksDev: the row count read on the device, nTracks then the capacity. hitStates: the per-hit states
  // of the final fit (storeHitStates), nTracks rows, nullptr = none; options: the outlier rejection. Asynchronous, no
  // host sync.
  void runFinalFit(Queue& queue,
                   ESView const& es,
                   ::mkfitdev::HitSoAConstView hits,
                   uint32_t nPixel,
                   ::mkfitdev::TrackSoAView tracks,
                   int nTracks,
                   FitCounters* counters,
                   bool useCpe = false,
                   ::mkfitdev::cpe::CpeTables cpe = {},
                   const ::mkfitdev::cpe::ClusterCpe* clusters = nullptr,
                   const int32_t* nTracksDev = nullptr,
                   ::mkfitdev::TrackHitStates* hitStates = nullptr,
                   FitOptions const& options = {});

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::fit

#endif
