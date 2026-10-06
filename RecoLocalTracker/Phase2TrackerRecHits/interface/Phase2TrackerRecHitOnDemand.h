#ifndef RecoLocalTracker_Phase2TrackerRecHits_Phase2TrackerRecHitOnDemand_h
#define RecoLocalTracker_Phase2TrackerRecHits_Phase2TrackerRecHitOnDemand_h

// The Phase2TrackerRecHit1D of an OT cluster key, made as Phase2TrackerRecHits::produce makes it, so it equals the
// legacy hit at that key (one rechit per cluster, in cluster order); for readers that need only a few hits.

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <vector>

#include "DataFormats/Common/interface/DetSetVectorNew.h"
#include "DataFormats/Common/interface/Handle.h"
#include "DataFormats/DetId/interface/DetId.h"
#include "DataFormats/Phase2TrackerCluster/interface/Phase2TrackerCluster1D.h"
#include "DataFormats/TrackerRecHit2D/interface/Phase2TrackerRecHit1D.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "Geometry/CommonTopologies/interface/GeomDet.h"
#include "Geometry/TrackerGeometryBuilder/interface/TrackerGeometry.h"
#include "RecoLocalTracker/ClusterParameterEstimator/interface/ClusterParameterEstimator.h"

class Phase2TrackerRecHitOnDemand {
public:
  using CPE = ClusterParameterEstimator<Phase2TrackerCluster1D>;

  // A detset's GeomDetUnit is looked up once, at its first made hit (memo, not a geometry lookup per hit).
  // Not thread-safe: one instance per module and event.
  Phase2TrackerRecHitOnDemand(edm::Handle<Phase2TrackerCluster1DCollectionNew> const& clusters,
                              TrackerGeometry const& geom,
                              CPE const& cpe)
      : clusters_(clusters), geom_(&geom), cpe_(&cpe) {
    auto const* d0 = clusters->data().data();
    first_.reserve(clusters->size());
    ids_.reserve(clusters->size());
    for (auto const& ds : *clusters) {
      if (ds.empty())
        continue;
      const uint32_t k = &*ds.begin() - d0;
      if (!first_.empty() && k < first_.back())
        throw cms::Exception("Phase2TrackerRecHitOnDemand") << "cluster detsets not in data order";
      first_.push_back(k);
      ids_.push_back(ds.detId());
    }
    dets_.assign(ids_.size(), nullptr);
  }

  uint32_t size() const { return clusters_->dataSize(); }

  GeomDetUnit const* detOfKey(uint32_t key) const {
    assert(!first_.empty() && key >= first_.front() && key < size());
    auto const i = std::upper_bound(first_.begin(), first_.end(), key) - first_.begin() - 1;
    auto& du = dets_[i];
    if (du == nullptr)
      du = geom_->idToDetUnit(DetId(ids_[i]));
    return du;
  }

  // the legacy hit at cluster key `key` (Phase2TrackerRecHits::produce)
  Phase2TrackerRecHit1D make(uint32_t key) const {
    GeomDetUnit const* du = detOfKey(key);
    auto const& cluster = clusters_->data()[key];
    const CPE::LocalValues lv = cpe_->localParameters(cluster, *du);
    return Phase2TrackerRecHit1D(lv.first, lv.second, *du, edmNew::makeRefTo(clusters_, &cluster));
  }

private:
  edm::Handle<Phase2TrackerCluster1DCollectionNew> clusters_;
  TrackerGeometry const* geom_;
  CPE const* cpe_;
  std::vector<uint32_t> first_;
  std::vector<uint32_t> ids_;
  mutable std::vector<GeomDetUnit const*> dets_;  // memo of idToDetUnit(ids_[i]), filled on first use
};

#endif
