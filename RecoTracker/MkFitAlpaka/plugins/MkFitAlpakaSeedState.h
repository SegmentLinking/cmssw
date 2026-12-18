#ifndef RecoTracker_MkFitAlpaka_plugins_MkFitAlpakaSeedState_h
#define RecoTracker_MkFitAlpaka_plugins_MkFitAlpakaSeedState_h

// HOST-ONLY: the state of one seed for the device build, from its TrajectorySeed, as MkFitSeedConverter makes it.
// No MkFitCore types, so that its unit test does not depend on how MkFitCore stores track errors.

#include <cstdint>
#include <cstring>

#include "DataFormats/GeometrySurface/interface/Surface.h"
#include "DataFormats/TrajectoryState/interface/PTrajectoryStateOnDet.h"
#include "MagneticField/Engine/interface/MagneticField.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackStateConversion.h"
#include "TrackingTools/TrajectoryState/interface/TrajectoryStateOnSurface.h"
#include "TrackingTools/TrajectoryState/interface/TrajectoryStateTransform.h"

namespace mkfitdev {

  // The starting state on its surface, its global parameters and its curvilinear errors (the leading 5x5 of a 6x6)
  // converted to CCS, in the layout of a seed row.
  inline void seedStateInCCS(PTrajectoryStateOnDet const& startingState,
                             Surface const& surface,
                             MagneticField const& field,
                             TrackParams& params,
                             TrackErrors& errors,
                             int16_t& charge) {
    const auto tsos = trajectoryStateTransform::transientState(startingState, &surface, &field);
    const auto& gpos = tsos.globalParameters().position();
    const auto& gmom = tsos.globalParameters().momentum();
    trackstate::SVector6 par(gpos.x(), gpos.y(), gpos.z(), gmom.x(), gmom.y(), gmom.z());
    const auto& cov = tsos.curvilinearError().matrix();
    trackstate::SMatrixSym66 err;  // the curvilinear 5x5, the conversion fills the rest
    for (int r = 0; r < 5; ++r)
      for (int c = r; c < 5; ++c)
        err.At(r, c) = cov[r][c];
    charge = tsos.charge();
    trackstate::convertFromGlbCurvilinearToCCS(par, err, charge);
    for (int k = 0; k < 6; ++k)
      params.v[k] = par[k];
    std::memcpy(errors.v, err.Array(), sizeof(TrackErrors::v));
  }

}  // namespace mkfitdev

#endif
