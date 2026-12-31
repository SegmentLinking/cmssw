// The LST track candidates become the build module's device seed rows; acquire() copies back one small record per TC,
// produce() makes the requested states with LSTOutputConverter's CMSSW objects and compacts the rows in TC order.
// Pixel tracks: without 'pixelTracks' (default) nothing of the legacy pixel chain is read: the pixel-track count is the
// pixel seed states' nTracks, the dropOTHitsPurePLS creator refits are left to the build module's LST seed fit (the
// device creator emulation, with the pixel seed as its fallback), a pixel placeholder state is made from the EventOfHits
// position and the geometry. With 'pixelTracks' (fallback): the legacy count, host refits with the SeedCreator on the
// legacy pixel tracks' TrackingRecHits (matched through 'pixelHits' when the EventOfHits' pixel rows are not the
// cluster keys).
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <alpaka/alpaka.hpp>

#include "DataFormats/DetId/interface/DetId.h"
#include "DataFormats/GeometryVector/interface/GlobalPoint.h"
#include "DataFormats/GeometryVector/interface/LocalPoint.h"
#include "DataFormats/Phase2TrackerCluster/interface/Phase2TrackerCluster1D.h"
#include "DataFormats/SiPixelDetId/interface/PixelSubdetector.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "DataFormats/TrackReco/interface/TrackExtra.h"
#include "DataFormats/TrackReco/interface/TrackFwd.h"
#include "DataFormats/TrackerCommon/interface/TrackerDetSide.h"
#include "DataFormats/TrackerCommon/interface/TrackerTopology.h"
#include "DataFormats/TrackerRecHit2D/interface/BaseTrackerRecHit.h"
#include "DataFormats/TrackingRecHit/interface/TrackingRecHitFwd.h"
#include "DataFormats/TrajectorySeed/interface/TrajectorySeedCollection.h"
#include "DataFormats/TrajectoryState/interface/LocalTrajectoryParameters.h"
#include "DataFormats/TrajectoryState/interface/PTrajectoryStateOnDet.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "Geometry/CommonTopologies/interface/GeomDet.h"
#include "Geometry/CommonTopologies/interface/GeomDetEnumerators.h"
#include "Geometry/Records/interface/TrackerDigiGeometryRecord.h"
#include "Geometry/Records/interface/TrackerTopologyRcd.h"
#include "Geometry/TrackerGeometryBuilder/interface/TrackerGeometry.h"
#include "Geometry/TrackerNumberingBuilder/interface/GeometricDet.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EDGetToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EDPutToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/Event.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EventSetup.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/MakerMacros.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/stream/SynchronizingEDProducer.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "MagneticField/Engine/interface/MagneticField.h"
#include "MagneticField/Records/interface/IdealMagneticFieldRecord.h"
#include "RecoLocalTracker/ClusterParameterEstimator/interface/ClusterParameterEstimator.h"
#include "RecoLocalTracker/Phase2TrackerRecHits/interface/Phase2TrackerRecHitOnDemand.h"
#include "RecoLocalTracker/Records/interface/TkPhase2OTCPERecord.h"
#include "RecoTracker/LSTCore/interface/alpaka/TrackCandidatesDeviceCollection.h"
#include "RecoTracker/MkFit/interface/MkFitClusterIndexToHit.h"
#include "RecoTracker/MkFit/interface/MkFitGeometry.h"
#include "RecoTracker/MkFitAlpaka/interface/StatusProduct.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/EventOfHitsProduct.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/StatusCollect.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/StatusProduct.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/TrackProduct.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/tracks/TrackSoADeviceCollection.h"
#include "RecoTracker/MkFitAlpaka/interface/seeds/SeedSoA.h"
#include "RecoTracker/MkFitCMS/interface/LayerNumberConverter.h"
#include "RecoTracker/MkFitCore/interface/MatrixSTypes.h"
#include "RecoTracker/MkFitCore/interface/Track.h"
#include "RecoTracker/MkFitCore/interface/TrackState.h"
#include "RecoTracker/MkFitCore/interface/TrackerInfo.h"
#include "RecoTracker/Record/interface/TrackerRecoGeometryRecord.h"
#include "RecoTracker/TkSeedGenerator/interface/SeedCreator.h"
#include "RecoTracker/TkSeedGenerator/interface/SeedCreatorFactory.h"
#include "RecoTracker/TkSeedingLayers/interface/SeedingHitSet.h"
#include "RecoTracker/TkTrackingRegions/interface/GlobalTrackingRegion.h"
#include "TrackingTools/TrajectoryState/interface/TrajectoryStateTransform.h"

#include "MkFitAlpakaSeedHandoffKernels.h"

namespace mkfitdev::handoff {
  // the det table by (mkFit layer, short id): built once per geometry for the job (the streams copy it to their device)
  struct HostTable {
    std::vector<DetInfo> dets;
    std::vector<int32_t> base;  // per mkFit layer: first row; base[nLayers] = rows
    std::vector<int8_t> isPixel;
    int32_t nLayers = 0;
  };
  struct HostTableCache {
    // cacheId: the TrackerRecoGeometryRecord's cache identifier (MkFitGeometry depends on the geometry and topology)
    std::shared_ptr<const HostTable> get(TrackerGeometry const& geom,
                                         TrackerTopology const& topo,
                                         MkFitGeometry const& mkg,
                                         unsigned long long cacheId) const {
      std::lock_guard<std::mutex> lk(mutex);
      if (key == cacheId && table)
        return table;
      auto t = std::make_shared<HostTable>();
      auto const& ti = mkg.trackerInfo();
      const int nL = ti.n_layers();
      t->nLayers = nL;
      t->base.assign(nL + 1, 0);
      for (int l = 0; l < nL; ++l)
        t->base[l + 1] = t->base[l] + ti[l].n_modules();
      t->dets.assign(std::max(t->base[nL], 1), DetInfo{0.f, -1, 0, 0, 0, 0, 0, 0u});
      t->isPixel.assign(std::max(nL, 1), 0);
      std::unordered_map<uint32_t, GeomDet const*> detById;
      for (auto const* d : geom.dets())
        detById.emplace(d->geographicalId().rawId(), d);
      // TrackerGeometry::moduleType from the GeometricDet name, as fillTestMap stores it: the type getDetectorType
      // returns, without its run-length scan per sensor
      std::unordered_map<uint32_t, int8_t> typeById;
      if (auto const* root = geom.trackerDet()) {
        for (auto const* g : root->deepComponents()) {
          std::string const& full = g->name();
          const auto mt = geom.moduleType(full.substr(full.find(':') + 1));
          typeById.emplace(
              g->geographicalId().rawId(),
              mt == TrackerGeometry::ModuleType::Ph2PSP ? 1 : (mt == TrackerGeometry::ModuleType::Ph2PSS ? 2 : 0));
        }
      }
      for (int l = 0; l < nL; ++l) {
        t->isPixel[l] = ti[l].is_pixel();
        for (int s = 0; s < ti[l].n_modules(); ++s) {
          const DetId id(ti[l].module_info(s).detid);
          auto const di = detById.find(id.rawId());  // mkFit layers may list ids without a det: no hit sits there
          if (di == detById.end())
            continue;
          GeomDet const* d = di->second;
          DetInfo& e = t->dets[t->base[l] + s];
          const auto sub = d->subDetector();
          e.sub = int16_t(sub);
          e.isOT = GeomDetEnumerators::isOuterTracker(sub);
          auto const& sf = d->surface();
          // LSTOutputConverter's order within a layer: the sensor plane nearer the origin first (localZ along the plane
          // normal: the radius of a flat barrel plane, |z| in the endcap, the matching distance for a tilted module)
          e.sortKey = std::abs(sf.localZ(GlobalPoint(0, 0, 0)));
          const int topoLayer = int(topo.layer(id));
          e.barrel = GeomDetEnumerators::isBarrel(sub);
          if (e.isOT) {  // the LST logical layer: barrel layers 1-6, endcap disks 7-11
            e.slot = int8_t(e.barrel ? topoLayer : 6 + topoLayer);
            e.stack = topo.stack(id);
          }
          if (auto const ti2 = typeById.find(id.rawId()); ti2 != typeById.end()) {
            e.type = ti2->second;
          } else if (d->isLeaf()) {  // a sensor that is not a GeometricDet leaf: TrackerGeometry's scan
            const auto mt = geom.getDetectorType(id);
            e.type =
                mt == TrackerGeometry::ModuleType::Ph2PSP ? 1 : (mt == TrackerGeometry::ModuleType::Ph2PSS ? 2 : 0);
          }  // else a composite (stack) det: no hit sits on it, its type is never read
        }
      }
      table = std::move(t);
      key = cacheId;
      return table;
    }
    mutable std::mutex mutex;
    mutable unsigned long long key = 0;
    mutable std::shared_ptr<const HostTable> table;
  };
}  // namespace mkfitdev::handoff

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  using namespace ::mkfitdev::handoff;

  class MkFitAlpakaSeedHandoff
      : public stream::SynchronizingEDProducer<edm::GlobalCache<::mkfitdev::handoff::HostTableCache>> {
  public:
    static std::unique_ptr<::mkfitdev::handoff::HostTableCache> initializeGlobalCache(edm::ParameterSet const&) {
      return std::make_unique<::mkfitdev::handoff::HostTableCache>();
    }
    static void globalEndJob(::mkfitdev::handoff::HostTableCache const*) {}

    MkFitAlpakaSeedHandoff(edm::ParameterSet const& cfg, ::mkfitdev::handoff::HostTableCache const*)
        : SynchronizingEDProducer<edm::GlobalCache<::mkfitdev::handoff::HostTableCache>>(cfg),
          lstToken_(consumes(cfg.getParameter<edm::InputTag>("lstOutput"))),
          statesToken_(consumes(cfg.getParameter<edm::InputTag>("pixelSeedStates"))),
          eohToken_(consumes(cfg.getParameter<edm::InputTag>("eventOfHits"))),
          otClustersToken_(consumes(cfg.getParameter<edm::InputTag>("otClusters"))),
          otCpeToken_(esConsumes(cfg.getParameter<edm::ESInputTag>("Phase2StripCPE"))),
          mfToken_(esConsumes()),
          tGeomToken_(esConsumes()),
          tTopoToken_(esConsumes()),
          mkFitGeomToken_(esConsumes()),
          includeFourthHit_(cfg.getParameter<bool>("includeFourthHit")),
          dropOTHitsPurePLS_(cfg.getParameter<bool>("dropOTHitsPurePLS")),
          maxITHitsToDrop_(cfg.getParameter<int>("maxITHitsToDropOTHitsPurePLS")),
          maxHostRequests_(cfg.getParameter<int>("maxHostRequests")),
          seedCreator_(SeedCreatorFactory::get()->create("SeedFromConsecutiveHitsCreator",
                                                         cfg.getParameter<edm::ParameterSet>("SeedCreatorPSet"),
                                                         consumesCollector())),
          seedsPutToken_(produces()),
          pixOfSeedPutToken_(produces("pixelTrackOfSeed")),
          statusPutToken_(produces("status")) {
      if (maxITHitsToDrop_ > kReqHits)
        throw cms::Exception("Configuration") << "MkFitAlpakaSeedHandoff: maxITHitsToDropOTHitsPurePLS "
                                              << maxITHitsToDrop_ << " > the request capacity " << kReqHits;
      if (maxHostRequests_ < 1)
        throw cms::Exception("Configuration") << "MkFitAlpakaSeedHandoff: maxHostRequests must be at least 1";
      if (auto const& t = cfg.getParameter<edm::InputTag>("pixelTracks"); !t.label().empty()) {
        pixelTracksToken_ = consumes(t);
        if (auto const& h = cfg.getParameter<edm::InputTag>("pixelHits"); !h.label().empty())
          pixelHitsToken_ = consumes(h);
      }
    }

    static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
      edm::ParameterSetDescription desc;
      desc.add<edm::InputTag>("lstOutput", edm::InputTag("hltLST"));
      desc.add<edm::InputTag>("pixelSeedStates", edm::InputTag("hltInputLSTDevice", "pixelSeedStates"))
          ->setComment("device pLS states + pixel seed hit lists per pixel track (hltInputLSTDevice)");
      desc.add<edm::InputTag>("eventOfHits", edm::InputTag("hltMkFitEventOfHits"));
      desc.add<edm::InputTag>("pixelTracks", edm::InputTag(""))
          ->setComment(
              "fallback: the legacy pixel tracks (their count; the dropOTHitsPurePLS creator refits and the pixel "
              "placeholder states on the host from their TrackingRecHits). Empty: no legacy pixel input (the count "
              "from pixelSeedStates' nTracks, the refits by the build module's LST seed fit, the placeholders from the "
              "EventOfHits)");
      desc.add<edm::InputTag>("otClusters", edm::InputTag("hltSiPhase2Clusters"));
      desc.add<edm::InputTag>("pixelHits", edm::InputTag(""))
          ->setComment(
              "the map of the EventOfHits' pixel rows to the legacy pixel rechits when the rows are not the cluster "
              "keys (EventOfHits pixelRowsFromSoA): the host requests' pixel hits are matched by the rows' clusters; "
              "empty: rows = cluster keys. Read only with pixelTracks");
      desc.add<edm::ESInputTag>("Phase2StripCPE", edm::ESInputTag("phase2StripCPEESProducer", "Phase2StripCPE"));
      desc.add<bool>("includeFourthHit", true);
      desc.add<bool>("dropOTHitsPurePLS", true);
      desc.add<int>("maxITHitsToDropOTHitsPurePLS", 3);
      desc.add<int>("maxHostRequests", 1024)
          ->setComment("rows whose state is made on the host, per event (more: no seed, counted in the status)");
      edm::ParameterSetDescription psd0;
      psd0.add<std::string>("ComponentName", std::string("SeedFromConsecutiveHitsCreator"));
      psd0.add<std::string>("propagator", std::string("PropagatorWithMaterial"));
      psd0.add<double>("SeedMomentumForBOFF", 5.0);
      psd0.add<double>("OriginTransverseErrorMultiplier", 1.0);
      psd0.add<double>("MinOneOverPtError", 1.0);
      psd0.add<std::string>("magneticField", std::string(""));
      psd0.add<std::string>("TTRHBuilder", std::string("WithTrackAngle"));
      psd0.add<bool>("forceKinematicWithRegionDirection", false);
      desc.add<edm::ParameterSetDescription>("SeedCreatorPSet", psd0);
      descriptions.addWithDefaultLabel(desc);
    }

    void acquire(device::Event const& iEvent, device::EventSetup const& iSetup) override {
      auto& queue = iEvent.queue();
      auto const& tcs = iEvent.get(lstToken_);
      auto const& states = iEvent.get(statesToken_);
      auto const& eoh = iEvent.get(eohToken_);
      cap_ = uint32_t(tcs.const_view().metadata().size());
      DevTables const& devTables = tables(queue, iSetup);
      HandoffConfig cfg{};
      const bool legacy = !pixelTracksToken_.isUninitialized();
      cfg.nPixTracks = legacy ? int32_t(iEvent.get(pixelTracksToken_).size()) : -1;
      cfg.deviceRefit = !legacy;
      cfg.nStates = int32_t(states.const_view().metadata().size());
      cfg.nLayers = devTables.nLayers;
      cfg.includeFourthHit = includeFourthHit_;
      cfg.dropOTHitsPurePLS = dropOTHitsPurePLS_;
      cfg.maxITHitsToDrop = maxITHitsToDrop_;
      cfg.maxHostRequests = maxHostRequests_;
      const uint32_t rowCapacity = std::max<uint32_t>(cap_, 1);
      rows_.emplace(queue, int32_t(rowCapacity));
      dInfo_.emplace(cms::alpakatools::make_device_buffer<RowInfo[]>(queue, rowCapacity));
      dReq_.emplace(cms::alpakatools::make_device_buffer<HostReq[]>(queue, maxHostRequests_));
      dCounts_.emplace(cms::alpakatools::make_device_buffer<HandoffCounts>(queue));
      alpaka::memset(queue, *dCounts_, 0);
      status_.emplace(queue);
      mkfitdev::zeroStatus(queue, *status_);
      ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::handoff::launchHandoffRows(queue,
                                                                         tcs.const_view(),
                                                                         cap_,
                                                                         states.const_view(),
                                                                         eoh.const_view().hits(),
                                                                         devTables.dets.data(),
                                                                         devTables.layerBase.data(),
                                                                         devTables.isPixel.data(),
                                                                         cfg,
                                                                         rows_->view(),
                                                                         dInfo_->data(),
                                                                         dReq_->data(),
                                                                         dCounts_->data(),
                                                                         status_->data());
      hInfo_.emplace(cms::alpakatools::make_host_buffer<RowInfo[]>(queue, rowCapacity));
      hReq_.emplace(cms::alpakatools::make_host_buffer<HostReq[]>(queue, maxHostRequests_));
      hCounts_.emplace(cms::alpakatools::make_host_buffer<HandoffCounts>(queue));
      alpaka::memcpy(queue, *hInfo_, *dInfo_);
      alpaka::memcpy(queue, *hReq_, *dReq_);
      alpaka::memcpy(queue, *hCounts_, *dCounts_);
    }

    void produce(device::Event& iEvent, device::EventSetup const& iSetup) override {
      auto& queue = iEvent.queue();
      const uint32_t nTC = uint32_t(hCounts_->data()->nTC);
      const int32_t nReqAll = hCounts_->data()->nRequests;
      RowInfo const* info = hInfo_->data();
      // host states for the requests (indexed by TC row)
      std::vector<int32_t> reqOfRow(nTC, -1);
      const int32_t nReq = std::min(nReqAll, maxHostRequests_);
      for (int32_t q = 0; q < nReq; ++q)
        if (uint32_t(hReq_->data()[q].tc) < nTC)
          reqOfRow[hReq_->data()[q].tc] = q;
      std::vector<HostState> made;
      std::vector<int32_t> madeOfReq(std::max(nReq, 1), -1);
      uint32_t nHostDrops = 0;  // requests whose state the host cannot make: no seed
      if (nReq > 0) {
        mkFitGeom_ = &iSetup.getData(mkFitGeomToken_);
        auto const& mf = iSetup.getData(mfToken_);
        auto const& geom = iSetup.getData(tGeomToken_);
        static const reco::TrackCollection kNoTracks;
        const bool legacy = !pixelTracksToken_.isUninitialized();
        auto const& pixelTracks = legacy ? iEvent.get(pixelTracksToken_) : kNoTracks;
        pixelRowHits_ = pixelHitsToken_.isUninitialized() ? nullptr : &iEvent.get(pixelHitsToken_).hits();
        std::optional<Phase2TrackerRecHitOnDemand> otOnDemand;
        for (int32_t q = 0; q < nReq; ++q) {
          HostReq const& r = hReq_->data()[q];
          HostState hs{};
          bool ok = false;
          if (r.kind == kHostOTState) {
            if (!otOnDemand)
              otOnDemand.emplace(static_cast<edm::Event const&>(iEvent).getHandle(otClustersToken_),
                                 geom,
                                 iSetup.getData(otCpeToken_));
            const auto hit = otOnDemand->make(uint32_t(r.hot[0].index));
            convert(placeholder(hit.localPosition(), hit.geographicalId().rawId()), &hit.det()->surface(), mf, hs);
            ok = true;
          } else if (!legacy && r.kind == kHostPixState) {
            // the placeholder on the last hit's module at its EventOfHits position (no legacy pixel rechit)
            if (auto const* det = pixelDet(r, geom)) {
              const auto lp = det->surface().toLocal(GlobalPoint(r.pos[0], r.pos[1], r.pos[2]));
              convert(placeholder(LocalPoint(lp.x(), lp.y()), det->geographicalId().rawId()), &det->surface(), mf, hs);
              ok = true;
            }
          } else if (r.e >= 0 && size_t(r.e) < pixelTracks.size()) {
            auto const hits = trackHits(pixelTracks[r.e], r, geom);
            if (int(hits.size()) == r.nHot) {
              if (r.kind == kHostPixState) {
                auto const* h = hits.back();
                convert(placeholder(h->localPosition(), h->geographicalId().rawId()), &h->det()->surface(), mf, hs);
                ok = true;
              } else if (r.kind == kHostRefit) {
                std::vector<SeedingHitSet::ConstRecHitPointer> hitsForRefit;
                hitsForRefit.reserve(hits.size());
                for (auto const* h : hits)
                  hitsForRefit.emplace_back(dynamic_cast<SeedingHitSet::ConstRecHitPointer>(h));
                GlobalTrackingRegion region;
                seedCreator_->init(region, static_cast<edm::EventSetup const&>(iSetup), nullptr);
                TrajectorySeedCollection seeds;
                seedCreator_->makeSeed(seeds, hitsForRefit);
                if (!seeds.empty()) {
                  convert(seeds[0].startingState(), &hits.back()->det()->surface(), mf, hs);
                  hs.nHot = r.nHot;
                  std::copy(r.hot, r.hot + r.nHot, hs.hot);
                  ok = true;
                }
              }
            }
          }
          if (ok) {
            madeOfReq[q] = int32_t(made.size());
            made.push_back(hs);
          } else if (!(r.kind == kHostRefit && uint32_t(r.tc) < nTC && info[r.tc].pixTrack >= 0)) {
            ++nHostDrops;  // a failed refit with a pixel seed keeps that seed (below)
          }
        }
      }
      if (nHostDrops > 0)
        mkfitdev::addStatus(queue, *status_, ::mkfitdev::kHandoffHostDrops, nHostDrops);
      // kept rows in TC order: label = output row
      auto hOut = cms::alpakatools::make_host_buffer<int32_t[]>(queue, std::max<uint32_t>(nTC, 1));
      std::vector<int> pixOfSeed;
      pixOfSeed.reserve(nTC);
      int32_t n = 0, ovf = 0;
      std::vector<HostState> placed;
      for (uint32_t r = 0; r < nTC; ++r) {
        int32_t o = -1;
        bool refitted = false;  // the row's state and hits are the host refit's
        const int kind = info[r].kind;
        if (kind == kDevice) {
          o = n++;
        } else if (kind == kHostRefit || kind == kHostPixState || kind == kHostOTState) {
          const int32_t q = reqOfRow[r];
          if (q >= 0 && madeOfReq[q] >= 0) {
            o = n++;
            HostState hs = made[madeOfReq[q]];
            hs.row = o;
            placed.push_back(hs);
            refitted = kind == kHostRefit;
          } else if (kind == kHostRefit && info[r].pixTrack >= 0) {
            o = n++;  // the refit failed: the row keeps the pixel seed, as LSTOutputConverter
          }
        }
        hOut.data()[r] = o;
        if (o >= 0) {
          pixOfSeed.push_back(refitted ? -1 : info[r].pixTrack);
          ovf += !refitted && info[r].nTot > ::mkfitdev::kMaxSeedHits;
        }
      }
      auto dOut = cms::alpakatools::make_device_buffer<int32_t[]>(queue, std::max<uint32_t>(nTC, 1));
      alpaka::memcpy(queue, dOut, hOut);
      const int32_t np = int32_t(placed.size());
      auto hStates = cms::alpakatools::make_host_buffer<HostState[]>(queue, std::max(np, 1));
      std::copy(placed.begin(), placed.end(), hStates.data());
      auto dStates = cms::alpakatools::make_device_buffer<HostState[]>(queue, std::max(np, 1));
      alpaka::memcpy(queue, dStates, hStates);
      mkfitdev::TrackSoADeviceCollection out(queue, std::max(n, 1));
      ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::handoff::launchHandoffCompact(
          queue, rows_->const_view(), dOut.data(), nTC, dStates.data(), np, ovf, n, out.view());
      iEvent.emplace(seedsPutToken_, std::move(out));
      iEvent.emplace(pixOfSeedPutToken_, std::move(pixOfSeed));
      iEvent.emplace(statusPutToken_, std::move(*status_));
      status_.reset();
      rows_.reset();
      dInfo_.reset();
      dReq_.reset();
      dCounts_.reset();
    }

  private:
    struct DevTables {
      cms::alpakatools::device_buffer<Device, DetInfo[]> dets;
      cms::alpakatools::device_buffer<Device, int32_t[]> layerBase;
      cms::alpakatools::device_buffer<Device, int8_t[]> isPixel;
      int32_t nLayers;
      unsigned long long key;
    };

    // the device copy of the job's det table, per device of this stream (rebuilt when the geometry changes)
    DevTables const& tables(Queue& queue, device::EventSetup const& iSetup) {
      auto const& mkg = iSetup.getData(mkFitGeomToken_);
      const unsigned long long cacheId =
          static_cast<edm::EventSetup const&>(iSetup).get<TrackerRecoGeometryRecord>().cacheIdentifier();
      const auto devKey = alpaka::getNativeHandle(alpaka::getDev(queue));
      auto it = tables_.find(devKey);
      if (it != tables_.end() && it->second.key == cacheId)
        return it->second;
      auto const host = globalCache()->get(iSetup.getData(tGeomToken_), iSetup.getData(tTopoToken_), mkg, cacheId);
      const int nL = host->nLayers;
      const int nd = int(host->dets.size());
      auto hDets = cms::alpakatools::make_host_buffer<DetInfo[]>(queue, nd);
      auto hBase = cms::alpakatools::make_host_buffer<int32_t[]>(queue, nL + 1);
      auto hPix = cms::alpakatools::make_host_buffer<int8_t[]>(queue, std::max(nL, 1));
      std::copy(host->dets.begin(), host->dets.end(), hDets.data());
      std::copy(host->base.begin(), host->base.end(), hBase.data());
      std::copy(host->isPixel.begin(), host->isPixel.end(), hPix.data());
      DevTables t{cms::alpakatools::make_device_buffer<DetInfo[]>(queue, nd),
                  cms::alpakatools::make_device_buffer<int32_t[]>(queue, nL + 1),
                  cms::alpakatools::make_device_buffer<int8_t[]>(queue, std::max(nL, 1)),
                  nL,
                  cacheId};
      alpaka::memcpy(queue, t.dets, hDets);
      alpaka::memcpy(queue, t.layerBase, hBase);
      alpaka::memcpy(queue, t.isPixel, hPix);
      tables_.erase(devKey);
      return tables_.emplace(devKey, std::move(t)).first->second;
    }

    // the pixel track's rechits for the request's hits (mkFit layer, cluster key), in the request's order
    std::vector<TrackingRecHit const*> trackHits(reco::Track const& trk,
                                                 HostReq const& r,
                                                 TrackerGeometry const& geom) const {
      std::vector<TrackingRecHit const*> out;
      for (int k = 0; k < r.nHot; ++k) {
        for (auto const* h : trk.recHits()) {
          if (!h->isValid())
            continue;
          auto const& b = static_cast<BaseTrackerRecHit const&>(*h);
          if (b.isMatched() || b.firstClusterRef().index() != clusterKey(b, r.hot[k].index))
            continue;
          const DetId id = h->geographicalId();
          if (mkFitLayer(id) != r.hot[k].layer)
            continue;
          out.push_back(h);
          break;
        }
      }
      return out;
    }
    int mkFitLayer(DetId id) const { return mkFitGeom_ ? mkFitGeom_->mkFitLayerNumber(id) : -1; }
    // the module of a state request's last hit (det table index = the mkFit layer's first row + short id in the layer)
    GeomDet const* pixelDet(HostReq const& r, TrackerGeometry const& geom) const {
      if (r.nHot < 1 || r.det < 0 || !mkFitGeom_)
        return nullptr;
      auto const& ti = mkFitGeom_->trackerInfo();
      const int layer = r.hot[r.nHot - 1].layer;
      if (layer < 0 || layer >= ti.n_layers())
        return nullptr;
      int base = 0;
      for (int l = 0; l < layer; ++l)
        base += ti[l].n_modules();
      const int sid = r.det - base;
      if (sid < 0 || sid >= ti[layer].n_modules())
        return nullptr;
      return geom.idToDet(DetId(ti[layer].module_info(sid).detid));
    }
    // the cluster key of an mkFit hit index (pixel: the key of the row's legacy rechit with pixelHits)
    uint32_t clusterKey(BaseTrackerRecHit const& b, int index) const {
      if (!pixelRowHits_ || !b.firstClusterRef().isPixel())
        return uint32_t(index);
      if (index < 0 || size_t(index) >= pixelRowHits_->size() || (*pixelRowHits_)[index] == nullptr)
        return ~0u;
      return static_cast<BaseTrackerRecHit const*>((*pixelRowHits_)[index])->firstClusterRef().index();
    }

    // a placeholder state (unit momentum along the module normal at the hit, unit errors); LSTOutputConverter skips
    // such a candidate
    static PTrajectoryStateOnDet placeholder(LocalPoint const& lp, uint32_t detId) {
      const LocalTrajectoryParameters ltp(1.f, 0.f, 0.f, lp.x(), lp.y(), 1.f);
      float errs[15] = {1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 1.f, 0.f, 1.f};
      return PTrajectoryStateOnDet(ltp, 1.f, errs, detId, 0);
    }
    // MkFitSeedConverter::convertSeeds for one state
    static void convert(PTrajectoryStateOnDet const& pst,
                        Surface const* surface,
                        MagneticField const& mf,
                        HostState& hs) {
      const auto tsos = trajectoryStateTransform::transientState(pst, surface, &mf);
      const auto& g = tsos.globalParameters();
      mkfit::SVector3 pos(g.position().x(), g.position().y(), g.position().z());
      mkfit::SVector3 mom(g.momentum().x(), g.momentum().y(), g.momentum().z());
      const auto& cov = tsos.curvilinearError().matrix();
      mkfit::SMatrixSym66 err;
      for (int i = 0; i < 5; ++i)
        for (int j = i; j < 5; ++j)
          err.At(i, j) = cov[i][j];
      mkfit::TrackState state(tsos.charge(), pos, mom, err);
      state.convertFromGlbCurvilinearToCCS();
      for (int k = 0; k < 6; ++k)
        hs.par[k] = state.parameters[k];
      std::memcpy(hs.err, state.errors.Array(), sizeof(float) * 21);
      hs.charge = int16_t(state.charge);
    }

  private:
    const device::EDGetToken<lst::TrackCandidatesBaseDeviceCollection> lstToken_;
    const device::EDGetToken<mkfitdev::TrackSoADeviceCollection> statesToken_;
    const device::EDGetToken<mkfitdev::EventOfHitsDeviceCollection> eohToken_;
    edm::EDGetTokenT<reco::TrackCollection> pixelTracksToken_;  // fallback only
    const edm::EDGetTokenT<Phase2TrackerCluster1DCollectionNew> otClustersToken_;
    edm::EDGetTokenT<MkFitClusterIndexToHit> pixelHitsToken_;
    std::vector<TrackingRecHit const*> const* pixelRowHits_ = nullptr;  // this event's (produce)
    const edm::ESGetToken<ClusterParameterEstimator<Phase2TrackerCluster1D>, TkPhase2OTCPERecord> otCpeToken_;
    const edm::ESGetToken<MagneticField, IdealMagneticFieldRecord> mfToken_;
    const edm::ESGetToken<TrackerGeometry, TrackerDigiGeometryRecord> tGeomToken_;
    const edm::ESGetToken<TrackerTopology, TrackerTopologyRcd> tTopoToken_;
    const edm::ESGetToken<MkFitGeometry, TrackerRecoGeometryRecord> mkFitGeomToken_;
    const bool includeFourthHit_;
    const bool dropOTHitsPurePLS_;
    const int maxITHitsToDrop_;
    const int32_t maxHostRequests_;
    std::unique_ptr<SeedCreator> seedCreator_;
    const device::EDPutToken<mkfitdev::TrackSoADeviceCollection> seedsPutToken_;
    const edm::EDPutTokenT<std::vector<int>> pixOfSeedPutToken_;
    const device::EDPutToken<mkfitdev::MkFitStatusDeviceObject> statusPutToken_;

    std::map<decltype(alpaka::getNativeHandle(std::declval<Device>())), DevTables> tables_;
    MkFitGeometry const* mkFitGeom_ = nullptr;
    // per event (acquire -> produce)
    uint32_t cap_ = 0;
    std::optional<mkfitdev::TrackSoADeviceCollection> rows_;
    std::optional<cms::alpakatools::device_buffer<Device, RowInfo[]>> dInfo_;
    std::optional<cms::alpakatools::device_buffer<Device, HostReq[]>> dReq_;
    std::optional<cms::alpakatools::device_buffer<Device, HandoffCounts>> dCounts_;
    std::optional<cms::alpakatools::host_buffer<RowInfo[]>> hInfo_;
    std::optional<cms::alpakatools::host_buffer<HostReq[]>> hReq_;
    std::optional<cms::alpakatools::host_buffer<HandoffCounts>> hCounts_;
    std::optional<mkfitdev::MkFitStatusDeviceObject> status_;
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

DEFINE_FWK_ALPAKA_MODULE(MkFitAlpakaSeedHandoff);
