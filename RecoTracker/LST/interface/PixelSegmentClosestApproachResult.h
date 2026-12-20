#ifndef RecoTracker_LST_interface_PixelSegmentClosestApproachResult_h
#define RecoTracker_LST_interface_PixelSegmentClosestApproachResult_h

#include <cstdint>

namespace lst {

  // On a failure (status not kValid) the momentum, dxy, dz, ptErr, etaErr and the charge are zero.
  struct PixelSegmentClosestApproach {
    enum Status : uint8_t {
      kValid = 0,
      // a state that is not a helix: the charge is 0
      kNotConverged = 1,
      // a non-finite input, momentum or output
      kNonFinite = 2,
    };
    float px, py, pz;     // momentum at the closest approach, GeV
    float dxy, dz;        // relative to the beam-spot point, as pixelSegmentImpactParameters
    float ptErr, etaErr;  // as pixelSegmentMomentumErrors, from the perigee (transverse curvature, theta) errors
    int8_t charge;
    uint8_t status;
  };

}  // namespace lst

#endif  // RecoTracker_LST_interface_PixelSegmentClosestApproachResult_h
