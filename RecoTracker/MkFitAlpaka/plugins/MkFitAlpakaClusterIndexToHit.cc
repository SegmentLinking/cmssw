// MkFitClusterIndexToHit replacements of the RecoTracker/MkFit hit converters under their menu labels:
// - MkFitAlpakaPhase2ClusterIndexToHit (OT, MkFitPhase2HitConverter): the map from OT cluster key to legacy rechit (as
//   mkfit::convertHits), without hit conversion; sizeFromClusters: one nullptr entry per OT cluster (no legacy OT
//   rechits, readers make the hits on demand).
// - MkFitAlpakaPixelClusterIndexToHit (pixel, MkFitSiPixelHitConverter): the map of the device EventOfHits' pixel rows
//   in pixel rechit SoA order (MkFitAlpakaEventOfHitsProducer pixelRowsFromSoA) to the legacy pixel rechits, for the
//   host readers (output conversion, host seed and pixel-track conversions, validation). Entry r = the rechit of SoA
//   row r = moduleStart[det] + originalId of its cluster; the row is accepted only if the SoA local position is bitwise
//   the rechit's (a copy of it), else (and for clusters without originalId) it is found by position in the module. A
//   host module off the device path: the device EventOfHits does not wait for the legacy clusters / rechits.
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <utility>

#include "DataFormats/Phase2TrackerCluster/interface/Phase2TrackerCluster1D.h"
#include "DataFormats/SiPixelCluster/interface/SiPixelCluster.h"
#include "DataFormats/TrackerRecHit2D/interface/Phase2TrackerRecHit1D.h"
#include "DataFormats/TrackerRecHit2D/interface/SiPixelRecHitCollection.h"
#include "DataFormats/TrackingRecHitSoA/interface/TrackingRecHitsHost.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Framework/interface/global/EDProducer.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "RecoTracker/MkFit/interface/MkFitClusterIndexToHit.h"

class MkFitAlpakaPhase2ClusterIndexToHit : public edm::global::EDProducer<> {
public:
  explicit MkFitAlpakaPhase2ClusterIndexToHit(edm::ParameterSet const& iConfig) : putToken_{produces()} {
    if (auto const& clusters = iConfig.getParameter<edm::InputTag>("sizeFromClusters"); !clusters.label().empty())
      clustersToken_ = consumes(clusters);
    else
      hitsToken_ = consumes(iConfig.getParameter<edm::InputTag>("hits"));
  }

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
    edm::ParameterSetDescription desc;
    desc.add("hits", edm::InputTag{"siPhase2RecHits"})->setComment("the legacy Phase-2 OT rechits");
    desc.add("sizeFromClusters", edm::InputTag{""})
        ->setComment("the OT clusters: one nullptr map entry per cluster, no rechits read (empty = use hits)");
    descriptions.addWithDefaultLabel(desc);
  }

  void produce(edm::StreamID, edm::Event& iEvent, edm::EventSetup const&) const override {
    MkFitClusterIndexToHit out;
    auto& map = out.hits();
    if (!clustersToken_.isUninitialized()) {
      map.resize(iEvent.get(clustersToken_).dataSize(), nullptr);
      iEvent.emplace(putToken_, std::move(out));
      return;
    }
    const auto& hits = iEvent.get(hitsToken_);
    if (!hits.empty()) {
      // convertHits size: max(last hit's cluster key + 1, dataSize())
      map.resize(std::max<std::size_t>(hits.data().back().firstClusterRef().index() + 1, hits.dataSize()), nullptr);
      for (const auto& ds : hits)
        for (const auto& hit : ds) {
          const auto key = hit.firstClusterRef().index();
          if (key >= map.size())
            map.resize(key + 1, nullptr);
          map[key] = &hit;
        }
    }
    iEvent.emplace(putToken_, std::move(out));
  }

private:
  edm::EDGetTokenT<Phase2TrackerRecHit1DCollectionNew> hitsToken_;
  edm::EDGetTokenT<Phase2TrackerCluster1DCollectionNew> clustersToken_;
  const edm::EDPutTokenT<MkFitClusterIndexToHit> putToken_;
};

DEFINE_FWK_MODULE(MkFitAlpakaPhase2ClusterIndexToHit);

class MkFitAlpakaPixelClusterIndexToHit : public edm::global::EDProducer<> {
public:
  explicit MkFitAlpakaPixelClusterIndexToHit(edm::ParameterSet const& iConfig)
      : soaToken_{consumes(iConfig.getParameter<edm::InputTag>("pixelSoA"))},
        hitsToken_{consumes(iConfig.getParameter<edm::InputTag>("pixelRecHits"))},
        putToken_{produces()} {}

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
    edm::ParameterSetDescription desc;
    desc.add("pixelSoA", edm::InputTag{"hltPhase2SiPixelRecHitsSoA"})
        ->setComment("the pixel rechit SoA (host copy): the device EventOfHits' pixel rows");
    desc.add("pixelRecHits", edm::InputTag{"hltSiPixelRecHits"})->setComment("the legacy pixel rechits of the SoA");
    descriptions.addWithDefaultLabel(desc);
  }

  void produce(edm::StreamID, edm::Event& iEvent, edm::EventSetup const&) const override {
    auto const& soa = iEvent.get(soaToken_);
    auto const& pixRH = iEvent.get(hitsToken_);
    const auto soaHits = soa.const_view().trackingHits();
    const auto soaModules = soa.const_view().hitModules();
    const uint32_t nSoa = soa.nHits(), nModules = soa.nModules();
    MkFitClusterIndexToHit out;
    auto& map = out.hits();
    map.resize(nSoa, nullptr);
    uint32_t keyMismatch = 0, positionSearch = 0, nHits = 0;
    for (const auto& ds : pixRH) {
      if (ds.empty())
        continue;
      const uint32_t gind = ds.begin()->det()->index();
      if (gind >= nModules)
        throw cms::Exception("MkFitAlpakaPixelClusterIndexToHit")
            << "det index " << gind << " beyond the " << nModules << " modules of the pixel rechit SoA";
      const uint32_t moduleBegin = soaModules[gind].moduleStart(),
                     moduleEnd = std::min(soaModules[gind + 1].moduleStart(), nSoa);
      for (const auto& hit : ds) {
        const float lx = hit.localPosition().x(), ly = hit.localPosition().y();
        const auto id = hit.cluster()->originalId();
        uint32_t row = nSoa;
        if (id != SiPixelCluster::invalidClusterId) {
          row = moduleBegin + id;
          // the SoA row of originalId must carry the legacy local position (bitwise: the legacy one is a copy)
          if (!(row < moduleEnd && soaHits[row].xLocal() == lx && soaHits[row].yLocal() == ly)) {
            ++keyMismatch;
            row = nSoa;
          }
        } else {
          ++positionSearch;
        }
        if (row == nSoa) {
          for (uint32_t candidate = moduleBegin; candidate < moduleEnd; ++candidate)
            if (soaHits[candidate].xLocal() == lx && soaHits[candidate].yLocal() == ly && map[candidate] == nullptr) {
              row = candidate;
              break;
            }
        }
        if (row >= nSoa || soaHits[row].detectorIndex() != gind || map[row] != nullptr)
          throw cms::Exception("MkFitAlpakaPixelClusterIndexToHit")
              << "pixel rechit of cluster key " << hit.cluster().key() << " (det index " << gind
              << ") has no free row in the pixel rechit SoA";
        map[row] = &hit;
        ++nHits;
      }
    }
    if ((keyMismatch > 0 || positionSearch > 0 || nHits != nSoa) && !warned_.exchange(true))
      edm::LogWarning("MkFitAlpakaPixelClusterIndexToHit")
          << "event " << iEvent.id().event() << ": " << nHits << " legacy pixel rechits for " << nSoa
          << " SoA rows; rows found by position: " << keyMismatch << " originalId mismatches, " << positionSearch
          << " clusters without originalId (first occurrence only)";
    iEvent.emplace(putToken_, std::move(out));
  }

private:
  const edm::EDGetTokenT<reco::TrackingRecHitHost> soaToken_;
  const edm::EDGetTokenT<SiPixelRecHitCollection> hitsToken_;
  const edm::EDPutTokenT<MkFitClusterIndexToHit> putToken_;
  mutable std::atomic<bool> warned_{false};
};

DEFINE_FWK_MODULE(MkFitAlpakaPixelClusterIndexToHit);
