#include <memory>

#include "DataFormats/GeometryVector/interface/GlobalPoint.h"
#include "DataFormats/GeometryVector/interface/GlobalVector.h"
#include "DataFormats/Math/interface/Point3D.h"
#include "DataFormats/Math/interface/Vector3D.h"
#include "DataFormats/TrackingRecHit/interface/TrackingRecHit.h"
#include "DataFormats/TrajectorySeed/interface/PropagationDirection.h"
#include "FWCore/Utilities/interface/do_nothing_deleter.h"
#include "RecoTracker/MkFit/interface/MkFitGeometry.h"
#include "RecoTracker/TransientTrackingRecHit/interface/Traj2TrackHits.h"
#include "TrackingTools/PatternTools/interface/TrajectoryMeasurement.h"

#include "RecoTracker/MkFit/interface/MkFitHitStateConversion.h"

namespace mkfit {

  reco::TrackExtra hitStatesTrackExtra(std::span<const HitStateOnTrack> states,
                                       std::span<const int> hot,
                                       TrackingRecHitCollection::const_iterator hits,
                                       const MagneticField& mf,
                                       const edm::RefToBase<TrajectorySeed>& seed) {
    const unsigned int nh = hot.size();
    const auto& innerHit = hits[0];
    const auto& outerHit = hits[nh - 1];
    const auto innerTsos = toTSOS(states[hot.front()], *innerHit.det(), mf);
    const auto outerTsos = toTSOS(states[hot.back()], *outerHit.det(), mf);
    const auto& ip = innerTsos.globalPosition();
    const auto& im = innerTsos.globalMomentum();
    const auto& op = outerTsos.globalPosition();
    const auto& om = outerTsos.globalMomentum();
    reco::TrackExtra extra(math::XYZPoint(op.x(), op.y(), op.z()),
                           math::XYZVector(om.x(), om.y(), om.z()),
                           true,
                           math::XYZPoint(ip.x(), ip.y(), ip.z()),
                           math::XYZVector(im.x(), im.y(), im.z()),
                           true,
                           outerTsos.curvilinearError().matrix(),
                           outerHit.geographicalId().rawId(),
                           innerTsos.curvilinearError().matrix(),
                           innerHit.geographicalId().rawId(),
                           alongMomentum,
                           seed);
    reco::TrackExtra::TrajParams trajParams;
    reco::TrackExtra::Chi2sFive chi2s;
    trajParams.reserve(nh);
    chi2s.reserve(nh);
    for (unsigned int k = 0; k < nh; ++k) {
      const auto& st = states[hot[k]];
      trajParams.emplace_back(st.par[0], st.par[1], st.par[2], st.par[3], st.par[4], st.pzSign, true);
      chi2s.push_back(Traj2TrackHits::toChi2x5(st.chi2));
    }
    extra.setTrajParams(std::move(trajParams), std::move(chi2s));
    return extra;
  }

  Trajectory hitStatesTrajectory(std::span<const HitStateOnTrack> states,
                                 std::span<const int> hot,
                                 TrackingRecHitCollection::const_iterator hits,
                                 const MagneticField& mf,
                                 const edm::RefToBase<TrajectorySeed>& seed,
                                 const MkFitGeometry& mkFitGeom) {
    const unsigned int nh = hot.size();
    Trajectory traj(std::shared_ptr<const TrajectorySeed>(seed.get(), edm::do_nothing_deleter()), alongMomentum);
    traj.setSeedRef(seed);
    traj.reserve(nh);
    for (unsigned int k = 0; k < nh; ++k) {
      const auto& st = states[hot[k]];
      const auto& hit = hits[k];
      traj.push(TrajectoryMeasurement(toTSOS(st, *hit.det(), mf),
                                      hit.cloneSH(),
                                      st.chi2,
                                      mkFitGeom.detLayers().at(mkFitGeom.mkFitLayerNumber(hit.geographicalId()))),
                st.chi2);
    }
    return traj;
  }

}  // namespace mkfit
