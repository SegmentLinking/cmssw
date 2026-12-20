#ifndef RecoTracker_LST_interface_BLFSeedFromState_h
#define RecoTracker_LST_interface_BLFSeedFromState_h

#include <cstdint>
#include <optional>
#include <span>

#include "DataFormats/TrackingRecHit/interface/TrackingRecHit.h"
#include "DataFormats/TrajectorySeed/interface/TrajectorySeed.h"
#include "RecoTracker/LSTCore/interface/SeedStateFitTypes.h"
#include "TrackingTools/TrajectoryState/interface/TrajectoryStateOnSurface.h"

class MagneticField;
class Plane;
class Propagator;

// A TrajectorySeed from an LST Broken Line Fit state, with no refit. All seed-making modules call these functions,
// compiled once in this library, so that a state gives bit-identical seeds in all of them.
namespace lst {

  enum class BLFSeedStatus : uint8_t {
    kOk = 0,
    kNotFitted,
    kNonFinite,
    kChargeMismatch,
    kNonPositiveVariance,
    // for a row that passes lst::checkState, this needs a bField that is zero or not finite
    kCurvilinearErrorNotPositive,
    kStepFailed,
    // the free state was attached to the surface without propagation
    kAttachedAfterFailedStep,
  };

  struct BLFStateOnPlane {
    BLFSeedStatus status;
    double pathLength;               // signed path length of the step, cm; 0 when attached or rejected
    TrajectoryStateOnSurface state;  // valid for kOk and kAttachedAfterFailedStep only
  };

  struct BLFSeed {
    BLFSeedStatus status;
    double pathLength;                   // as BLFStateOnPlane::pathLength
    std::optional<TrajectorySeed> seed;  // for kOk and kAttachedAfterFailedStep only
  };

  // The state on a plane: the free state from the row (momentum bField / |kappa|, bField the positive value LST
  // stores) with its curvilinear error, propagated with propagator, which must be any-direction (else a LogicError).
  // If the step fails the state is rejected, or attached to the plane as it is with attachIfStepFails. plane must be
  // reference counted: the returned TrajectoryStateOnSurface keeps a pointer to it.
  BLFStateOnPlane blfStateOnPlane(BLFStateRow const& row,
                                  uint8_t nFit,
                                  float bField,
                                  Plane const& plane,
                                  MagneticField const& magneticField,
                                  Propagator const& propagator,
                                  bool attachIfStepFails);

  // The seed of the fitted state on the surface of the last hit's detector. hits: inside out, the hit the state sits
  // on last; an empty list, a null hit or a last hit without a detector is a LogicError.
  BLFSeed blfSeedFromState(BLFStateRow const& row,
                           uint8_t nFit,
                           float bField,
                           std::span<TrackingRecHit const* const> hits,
                           MagneticField const& magneticField,
                           Propagator const& propagator,
                           bool attachIfStepFails);

}  // namespace lst

#endif  // RecoTracker_LST_interface_BLFSeedFromState_h
