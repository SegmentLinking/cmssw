#ifndef RecoTracker_MkFit_MkFitHitStateConversion_h
#define RecoTracker_MkFit_MkFitHitStateConversion_h

// The final fit's per-hit states (mkfit::HitStateOnTrack) in the products of the output conversion, as TrackProducer
// stores its fit (KfTrackProducerBase::putInEvt). Shared by MkFitOutputTrackConverter and the device fit's
// MkFitAlpakaOutputTrackConverter.

#include <span>

#include "DataFormats/Common/interface/RefToBase.h"
#include "DataFormats/Math/interface/AlgebraicROOTObjects.h"
#include "DataFormats/TrackReco/interface/TrackExtra.h"
#include "DataFormats/TrackingRecHit/interface/TrackingRecHitFwd.h"
#include "DataFormats/TrajectorySeed/interface/TrajectorySeed.h"
#include "DataFormats/TrajectoryState/interface/LocalTrajectoryParameters.h"
#include "Geometry/CommonTopologies/interface/GeomDet.h"
#include "MagneticField/Engine/interface/MagneticField.h"
#include "RecoTracker/MkFitCore/interface/HitStateOnTrack.h"
#include "TrackingTools/PatternTools/interface/Trajectory.h"
#include "TrackingTools/TrajectoryParametrization/interface/LocalTrajectoryError.h"
#include "TrackingTools/TrajectoryState/interface/TrajectoryStateOnSurface.h"

class MkFitGeometry;

namespace mkfit {

  // a final-fit state on its hit's module: HitStateOnTrack, or a state with the same par, err and pzSign (that
  // module's local frame)
  template <typename State>
  TrajectoryStateOnSurface toTSOS(const State& st, const GeomDet& det, const MagneticField& mf) {
    AlgebraicSymMatrix55 m;
    for (int i = 0; i < 5; ++i)
      for (int j = 0; j <= i; ++j)
        m(i, j) = st.err[i * (i + 1) / 2 + j];
    return TrajectoryStateOnSurface(
        LocalTrajectoryParameters(st.par[0], st.par[1], st.par[2], st.par[3], st.par[4], st.pzSign, true),
        LocalTrajectoryError(m),
        det.surface(),
        &mf);
  }

  // The TrackExtra of a converted track (without its hit references) and its Trajectory: inner and outer state, a
  // local state and a chi2 per hit. hits = the track's rec hits in the order of the fit, states[hot[k]] = the valid
  // state at hits[k].
  reco::TrackExtra hitStatesTrackExtra(std::span<const HitStateOnTrack> states,
                                       std::span<const int> hot,
                                       TrackingRecHitCollection::const_iterator hits,
                                       const MagneticField& mf,
                                       const edm::RefToBase<TrajectorySeed>& seed);
  Trajectory hitStatesTrajectory(std::span<const HitStateOnTrack> states,
                                 std::span<const int> hot,
                                 TrackingRecHitCollection::const_iterator hits,
                                 const MagneticField& mf,
                                 const edm::RefToBase<TrajectorySeed>& seed,
                                 const MkFitGeometry& mkFitGeom);

}  // namespace mkfit

#endif
