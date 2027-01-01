#ifndef RecoTracker_LST_interface_PixelSegmentClosestApproachFromPixelTrack_h
#define RecoTracker_LST_interface_PixelSegmentClosestApproachFromPixelTrack_h

#include <cmath>
#include <cstdint>

#include <alpaka/alpaka.hpp>

#include "RecoTracker/LST/interface/PixelSegmentClosestApproachResult.h"
#include "RecoTracker/LSTCore/interface/PixelSegmentParameters.h"

namespace lst {

  // The pLS quantities at the closest approach to the beam spot, from the pixel-track state (phi, tip, q/pT, cot(theta),
  // zip) in the SoA: dxy = -tip, dz = zip, pT = 1 / |q/pT|, errors from rho = -B q/pT, theta; bField is B in GeV/cm.
  // The charge is `charge`, that of the pLS seed state. kNonFinite for q/pT = 0, kNotConverged for charge = 0.
  template <typename TrackView>
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE PixelSegmentClosestApproach
  closestApproachFromPixelTrack(TrackView const& tracks, int32_t track, float bField, int8_t charge) {
    PixelSegmentClosestApproach result{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0, PixelSegmentClosestApproach::kValid};
    const float phi = tracks[track].state()(0);
    const float tip = tracks[track].state()(1);
    const float qOverPt = tracks[track].state()(2);
    const float cotTheta = tracks[track].state()(3);
    const float zip = tracks[track].state()(4);
    const float varQOverPt = tracks[track].covariance()(9);
    const float covQOverPtCot = tracks[track].covariance()(10);
    const float varCot = tracks[track].covariance()(12);
    if (qOverPt == 0.f) {
      result.status = PixelSegmentClosestApproach::kNonFinite;
      return result;
    }

    const float pt = 1.f / std::abs(qOverPt);
    const float px = pt * std::cos(phi), py = pt * std::sin(phi), pz = pt * cotTheta;
    const float dxy = -tip, dz = zip;
    const double sinTheta2 = 1. / (1. + double(cotTheta) * cotTheta);
    const double b = bField;
    float ptErr = 0.f, etaErr = 0.f;
    pixelSegmentMomentumErrors(pt,
                               std::sqrt(double(pt) * pt + double(pz) * pz),
                               pz,
                               qOverPt > 0.f ? 1. : -1.,
                               b * b * varQOverPt,
                               b * sinTheta2 * covQOverPtCot,
                               sinTheta2 * sinTheta2 * varCot,
                               ptErr,
                               etaErr);

    if (!(std::isfinite(px) && std::isfinite(py) && std::isfinite(pz) && std::isfinite(dxy) && std::isfinite(dz) &&
          std::isfinite(ptErr) && std::isfinite(etaErr))) {
      result.status = PixelSegmentClosestApproach::kNonFinite;
      return result;
    }
    if (charge == 0) {
      result.status = PixelSegmentClosestApproach::kNotConverged;
      return result;
    }
    result.px = px;
    result.py = py;
    result.pz = pz;
    result.dxy = dxy;
    result.dz = dz;
    result.ptErr = ptErr;
    result.etaErr = etaErr;
    result.charge = charge;
    return result;
  }

}  // namespace lst

#endif  // RecoTracker_LST_interface_PixelSegmentClosestApproachFromPixelTrack_h
