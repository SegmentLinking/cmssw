#ifndef RecoTracker_LSTCore_interface_OTHitCovariance_h
#define RecoTracker_LSTCore_interface_OTHitCovariance_h

#include <cstdint>

#include <alpaka/alpaka.hpp>

#include "DataFormats/GeometrySurface/interface/SOARotation.h"
#include "DataFormats/TrackingRecHitSoA/interface/Phase2OTRecHitsSoA.h"
#include "RecoLocalTracker/Phase2TrackerRecHits/interface/Phase2OTModuleParamsHost.h"

namespace lst {

  // global covariance (xx, xy, yy, xz, yz, zz) of a hit with uncorrelated local variances varX, varY
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void hitCovariance(SOAFrame<float> const& frame,
                                                         float varX,
                                                         float varY,
                                                         float cov[6]) {
    frame.toGlobal(varX, 0.f, varY, cov);
  }

  // What the global covariance of an OT hit is computed from instead of storing it for every OT row: the OT rechits
  // (row r is OT row r of the LST input) and the OT module table (local variances and frame per moduleIndex).
  struct OTHitCovarianceInputs {
    ::reco::Phase2OTRecHitsConstView otRecHits;
    Phase2OTModuleParamsSoA::ConstView otModules;

    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void covariance(uint32_t row, float cov[6]) const {
      auto const module = otModules[otRecHits.moduleIndex()[row]];
      hitCovariance(module.frame(), module.xerrLocal(), module.yerrLocal(), cov);
    }
  };

}  // namespace lst

#endif
