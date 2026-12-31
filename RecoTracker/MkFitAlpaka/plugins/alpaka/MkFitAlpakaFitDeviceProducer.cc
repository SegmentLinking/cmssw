// The mkFit final fit on the device in place of MkFitFitProducer (candCutSel, then the fit, with its outlier
// rejection); produce() does not block on device work except with clusterSource "tracks" (CPU backends), which computes
// only the selected hits' CPE inputs.
// pixelSoA set (the EventOfHits' pixel rows in pixel rechit SoA order, its pixelRowsFromSoA): clusterSource "device"
// takes the per-row cluster references from the SoA on the device (no legacy cluster input); "tracks" / "host" (CPU
// backends only) map the legacy clusters to their SoA rows (moduleStart + originalId).

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <alpaka/alpaka.hpp>

#include "DataFormats/Common/interface/DetSetVectorNew.h"
#include "DataFormats/Portable/interface/alpaka/PortableCollection.h"
#include "DataFormats/SiPixelCluster/interface/SiPixelCluster.h"
#include "DataFormats/SiPixelClusterSoA/interface/alpaka/SiPixelClustersSoACollection.h"
#include "DataFormats/SiPixelDigiSoA/interface/alpaka/SiPixelDigisSoACollection.h"
#include "DataFormats/TrackingRecHitSoA/interface/alpaka/TrackingRecHitsSoACollection.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/ESInputTag.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EDGetToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EDPutToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/ESGetToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/Event.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EventSetup.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/MakerMacros.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/global/EDProducer.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "RecoLocalTracker/Records/interface/PixelCPEFastParamsRecord.h"
#include "RecoTracker/MkFit/interface/MkFitClusterIndexToHit.h"
#include "RecoTracker/MkFitAlpaka/interface/StatusProduct.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESView.h"
#include "RecoTracker/MkFitAlpaka/interface/fit/CpeGeneric.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackSoA.h"
#include "RecoTracker/Record/interface/TrackerRecoGeometryRecord.h"

#include "RecoTracker/MkFitAlpaka/interface/SupportedConfig.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/Backend.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/EventOfHitsProduct.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/StatusCollect.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/StatusProduct.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/tracks/TrackHitStatesDeviceCollection.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/tracks/TrackSoADeviceCollection.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESData.h"
#include "RecoTracker/MkFitAlpaka/interface/fit/CpeESData.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/alpaka/EventOfHitsDeviceCollections.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/engine/FitHandoff.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/fit/FitTracks.h"

#include "MkFitAlpakaClusterCpe.h"
#include "MkFitAlpakaReleaseOrder.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  class MkFitAlpakaFitDeviceProducer : public global::EDProducer<> {
  public:
    explicit MkFitAlpakaFitDeviceProducer(edm::ParameterSet const& iConfig)
        : EDProducer<>(iConfig),
          tracksToken_{consumes(iConfig.getParameter<edm::InputTag>("tracks"))},
          eohToken_{consumes(iConfig.getParameter<edm::InputTag>("eventOfHits"))},
          nPixelToken_{consumes(iConfig.getParameter<edm::InputTag>("nPixelHits"))},
          esToken_{esConsumes(iConfig.getParameter<edm::ESInputTag>("esData"))},
          putToken_{produces()},
          statusToken_{produces()},
          useCpe_{iConfig.getParameter<bool>("cpe")},
          storeHitStates_{iConfig.getParameter<bool>("storeHitStates")},
          fitOptions_{float(iConfig.getParameter<double>("estimateCut")),
                      iConfig.getParameter<int>("maxNumberOfOutliers"),
                      float(iConfig.getParameter<double>("maxFractionOutliers"))} {
      if (storeHitStates_)
        hitStatesToken_ = produces();
      if (auto const& queueTag = iConfig.getParameter<edm::InputTag>("eventOfHitsQueue"); !queueTag.label().empty())
        eohQueueToken_ = consumes(queueTag);
      if (auto const& queueTag = iConfig.getParameter<edm::InputTag>("tracksQueue"); !queueTag.label().empty())
        tracksQueueToken_ = consumes(queueTag);
      sel_.enabled = iConfig.getParameter<bool>("candCutSel");
      sel_.minPt = float(iConfig.getParameter<double>("candMinPtCut"));
      sel_.minNHits = iConfig.getParameter<int>("candMinNHitsCut");
      sel_.minPtRelaxed = float(iConfig.getParameter<double>("candMinPtRelaxedCut"));
      sel_.minAbsEtaRelaxed = float(iConfig.getParameter<double>("candMinAbsEtaForRelaxedCut"));
      if (auto const& soaTag = iConfig.getParameter<edm::InputTag>("pixelSoA"); useCpe_ && !soaTag.label().empty()) {
        soaRows_ = true;
        pixelSoAToken_ = consumes(soaTag);
      }
      if (useCpe_) {
        const auto src = iConfig.getParameter<std::string>("clusterSource");
        if (src != "auto" && src != "host" && src != "device" && src != "tracks")
          throw cms::Exception("Configuration")
              << "MkFitAlpakaFitDeviceProducer: clusterSource must be auto, device, tracks or host";
        if (src == "tracks" && !mkfitdev::kCpuBackend)
          throw cms::Exception("Configuration")
              << "MkFitAlpakaFitDeviceProducer: clusterSource tracks is for CPU backends";
        // auto without a cluster SoA (pixelClustersSoA empty, e.g. offline): host values on GPU backends
        const bool haveSoA = !iConfig.getParameter<edm::InputTag>("pixelClustersSoA").label().empty();
        clusTracks_ = src == "tracks" || (src == "auto" && mkfitdev::kCpuBackend);
        clusDevice_ = src == "device" || (src == "auto" && !mkfitdev::kCpuBackend && haveSoA);
        if (soaRows_ && !clusDevice_ && !mkfitdev::kCpuBackend)
          throw cms::Exception("Configuration")
              << "MkFitAlpakaFitDeviceProducer: with pixelSoA a GPU backend needs clusterSource device or auto";
        if (!(soaRows_ && clusDevice_))  // the SoA rows on the device need no legacy clusters
          clusterCollToken_ = consumes(iConfig.getParameter<edm::InputTag>("pixelClusters"));
        if (clusDevice_) {
          digisToken_ = consumes(iConfig.getParameter<edm::InputTag>("pixelClustersSoA"));
          clustersSoAToken_ = consumes(iConfig.getParameter<edm::InputTag>("pixelClustersSoA"));
        }
        cpeToken_ = esConsumes(edm::ESInputTag("", iConfig.getParameter<std::string>("cpeTables")));
      }
    }

    static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
      edm::ParameterSetDescription desc;
      desc.add<edm::InputTag>("tracks", edm::InputTag("hltInitialStepTrackCandidatesMkFitDevice"))
          ->setComment("device TrackSoA of the building (MkFitAlpakaBuildProducer)");
      desc.add<edm::InputTag>("eventOfHits", edm::InputTag("hltMkFitEventOfHits"))
          ->setComment("device EventOfHits product (hits block, same rows as the hit wrappers)");
      desc.add<edm::InputTag>("eventOfHitsQueue", edm::InputTag(""))
          ->setComment("the EventOfHits allocation queue (instance 'queue'), set when it is deleted early");
      desc.add<edm::InputTag>("tracksQueue", edm::InputTag(""))
          ->setComment("the building TrackSoA allocation queue (instance 'queue'), set when it is deleted early");
      desc.add<edm::InputTag>("nPixelHits", edm::InputTag("hltMkFitEventOfHits", "nPixel"))
          ->setComment("the EventOfHits' pixel row count (strip hit row base)");
      desc.add<edm::ESInputTag>("esData", edm::ESInputTag("", ""));
      desc.add<bool>("candCutSel", false);
      desc.add<double>("candMinPtCut", 0);
      desc.add<int>("candMinNHitsCut", 0);
      desc.add<double>("candMinPtRelaxedCut", 0);
      desc.add<double>("candMinAbsEtaForRelaxedCut", 0);
      desc.add<double>("estimateCut", 20.)
          ->setComment(
              "outlier rejection of the final fit (MkFitFitProducer): a hit with a chi2 against the prediction from "
              "the other hits above this is an outlier; <= 0: no outlier rejection");
      desc.add<int>("maxNumberOfOutliers", 3)->setComment("with more outliers than this, remove the outermost hit");
      desc.add<double>("maxFractionOutliers", 0.3)
          ->setComment("with more outliers than this fraction of the hits, remove the outermost hit");
      desc.add<bool>("cpe", true)
          ->setComment("device PixelCPEGeneric with track angles (as MkFitFitProducer); false = no-CPE");
      desc.add<std::string>("cpeTables", "MkFitAlpakaFitCpe");
      desc.add<bool>("storeHitStates", false)
          ->setComment("also produce the per-hit smoothed states of the fit, TrackHitStates (MkFitFitProducer)");
      desc.add<edm::InputTag>("pixelClusters", edm::InputTag("hltSiPixelClusters"))
          ->setComment("the clusters of the pixel rechits (mkFit pixel hit row = cluster key unless pixelSoA)");
      desc.add<edm::InputTag>("pixelSoA", edm::InputTag(""))
          ->setComment(
              "the pixel rechit SoA when the EventOfHits' pixel rows are in its order (EventOfHits pixelRowsFromSoA); "
              "empty: the rows are the legacy cluster keys");
      desc.add<std::string>("clusterSource", "auto")
          ->setComment(
              "CPE cluster quantities: auto (device on GPU, tracks on CPU) | device (from the pixel digi/cluster "
              "SoA) | tracks (CPU backends: host, hits on the selected tracks only) | host (all hits)");
      desc.add<edm::InputTag>("pixelClustersSoA", edm::InputTag("hltPhase2SiPixelClustersSoA"))
          ->setComment(
              "producer of the pixel digi + cluster SoA (SiPixelDigisSoACollection, SiPixelClustersSoACollection); "
              "empty: clusterSource auto takes the host values on GPU backends");
      descriptions.addWithDefaultLabel(desc);
    }

    void produce(edm::StreamID, device::Event& iEvent, device::EventSetup const& iSetup) const override {
      auto const& inD = iEvent.get(tracksToken_);  // first: take over the building's queue
      auto& queue = iEvent.queue();
      const int capacity = inD.const_view().metadata().size();
      mkfitdev::TrackSoADeviceCollection out(queue, capacity);
      // per-event status (fit overflow / hit-count mismatch, CPE cluster consistency)
      mkfitdev::MkFitStatusDeviceObject status(queue);
      mkfitdev::zeroStatus(queue, status);
      // the per-hit states: one row per TrackSoA row (with storeHitStates)
      std::optional<mkfitdev::TrackHitStatesDeviceCollection> hitStates;
      if (storeHitStates_)
        hitStates.emplace(queue, capacity);
      if (capacity == 0) {  // skipped or seedless event; zero-filled scalars
        auto buf = out.buffer();
        alpaka::memset(queue, buf, 0x00);
        iEvent.emplace(putToken_, std::move(out));
        iEvent.emplace(statusToken_, std::move(status));
        if (hitStates)
          iEvent.emplace(hitStatesToken_, std::move(*hitStates));
        return;
      }
      auto const& es = iSetup.getData(esToken_);
      ::mkfitdev::checkSupportedFitConfig(es.hostConfigValue());
      const uint32_t nPix = iEvent.get(nPixelToken_);

      // 1. candCutSel on the device, order-preserving; out.nTracks() = kept count (device)
      mkfitdev::handoff::selectFitInput(queue, inD.const_view(), capacity, sel_, out.view());

      // 2. CPE cluster quantities (clusterSource): device kernels from the pixel digi/cluster SoA (GPU), host values for
      //    the hits on the selected tracks (CPU backends), or host values for every pixel hit (host / fallback)
      ::mkfitdev::cpe::CpeTables dCpe{};
      mkfitdev::cpe::ClusterCpeRows clus;
      if (useCpe_) {
        auto const& cpeES = iSetup.getData(cpeToken_);
        dCpe = cpeES.view();
        std::vector<uint8_t> need;
        if (clusTracks_) {  // CPU backends: the selection above has completed (blocking queue); hits on its tracks only
          alpaka::wait(queue);  // no-op for the blocking serial queue, keeps the contract explicit
          need = neededOnTracks(es.view(), out.const_view(), nPix);
        }
        // SoA rows: the pixel rechit SoA's moduleStart and detectorIndex columns
        std::optional<mkfitdev::cpe::SoARows> soa;
        if (soaRows_) {
          auto const& soaColl = iEvent.get(pixelSoAToken_);
          if (soaColl.nHits() != nPix)
            throw cms::Exception("MkFitAlpakaFitDeviceProducer")
                << "pixelSoA has " << soaColl.nHits() << " rows for " << nPix << " EventOfHits pixel rows";
          const auto soaView = soaColl.const_view();
          soa.emplace(mkfitdev::cpe::SoARows{soaView.hitModules().metadata().addressOf_moduleStart(),
                                             soaView.trackingHits().metadata().addressOf_detectorIndex()});
        }
        clus = mkfitdev::cpe::prepareClusterCpe(
            queue,
            *cpeES.host,
            clusterCollToken_.isUninitialized() ? nullptr : &iEvent.get(clusterCollToken_),
            nPix,
            clusTracks_ ? &need : nullptr,
            clusDevice_,
            clusDevice_ ? &iEvent.get(digisToken_) : nullptr,
            clusDevice_ ? &iEvent.get(clustersSoAToken_) : nullptr,
            soa ? &*soa : nullptr);
      }

      // 3. the fit, in place on the selected rows; row count from the device
      auto dCounters = cms::alpakatools::make_device_buffer<mkfitdev::fit::FitCounters>(queue);
      alpaka::memset(queue, dCounters, 0);
      const auto eohHits = iEvent.get(eohToken_).const_view().hits();
      // The EventOfHits hit rows are the pixel rows of the pixel hit map, then the strip rows: nPix is the strip row
      // base of the track hit indices.
      if (uint32_t(eohHits.metadata().size()) < nPix)
        throw cms::Exception("Configuration") << "MkFitAlpakaFitDeviceProducer: the EventOfHits has "
                                              << eohHits.metadata().size() << " hit rows, fewer than the " << nPix
                                              << " pixel rows of nPixelHits; both must come from the same EventOfHits";
      mkfitdev::fit::runFinalFit(queue,
                                 es.view(),
                                 eohHits,
                                 nPix,
                                 out.view(),
                                 capacity,
                                 dCounters.data(),
                                 useCpe_,
                                 dCpe,
                                 clus.rows,
                                 &out.view().nTracks(),
                                 hitStates ? hitStates->view().metadata().addressOf_hitStates() : nullptr,
                                 fitOptions_);
      {
        mkfitdev::StatusSources src;
        src.add(&dCounters.data()->nOverflow, ::mkfitdev::kFitOverflow);
        src.add(&dCounters.data()->nHitCountMismatch, ::mkfitdev::kFitHitCountMismatch);
        if (clus.counters) {
          src.add(&clus.counters->data()->nClusterOverflow, ::mkfitdev::kCpeClusterOverflow);
          src.add(&clus.counters->data()->nRefOutOfRange, ::mkfitdev::kCpeClusterRefErrors);
        }
        mkfitdev::collectStatus(queue, status, src);
      }
      if (!eohQueueToken_.isUninitialized())
        mkfitdev::orderReleaseAfterReads(queue, iEvent.get(eohQueueToken_));
      if (!tracksQueueToken_.isUninitialized())
        mkfitdev::orderReleaseAfterReads(queue, iEvent.get(tracksQueueToken_));
      iEvent.emplace(putToken_, std::move(out));
      iEvent.emplace(statusToken_, std::move(status));
      if (hitStates)
        iEvent.emplace(hitStatesToken_, std::move(*hitStates));
    }

  private:
    // CPU backends: the pixel rows of the hits on the selected tracks (the rows whose ClusterCpe the fit reads)
    static std::vector<uint8_t> neededOnTracks(::mkfitdev::ESView const& es,
                                               ::mkfitdev::TrackSoAConstView trk,
                                               uint32_t nPix) {
      std::vector<uint8_t> need(nPix, 0);
      for (int itrack = 0; itrack < trk.nTracks(); ++itrack) {
        const int nh = std::min<int>(trk[itrack].nTotalHits(), ::mkfitdev::kMaxTrkHits);
        for (int ihit = 0; ihit < nh; ++ihit) {
          const auto hot = trk[itrack].hits().hot[ihit];
          if (hot.index >= 0 && uint32_t(hot.index) < nPix && es.layers[hot.layer].is_pixel())
            need[hot.index] = 1;
        }
      }
      return need;
    }

    const device::EDGetToken<mkfitdev::TrackSoADeviceCollection> tracksToken_;
    const device::EDGetToken<mkfitdev::EventOfHitsDeviceCollection> eohToken_;
    edm::EDGetTokenT<unsigned long long> eohQueueToken_, tracksQueueToken_;
    const edm::EDGetTokenT<unsigned int> nPixelToken_;
    const device::ESGetToken<::mkfitdev::ESData<Device>, TrackerRecoGeometryRecord> esToken_;
    const device::EDPutToken<mkfitdev::TrackSoADeviceCollection> putToken_;
    const device::EDPutToken<mkfitdev::MkFitStatusDeviceObject> statusToken_;
    const bool useCpe_;
    const bool storeHitStates_;
    const mkfitdev::fit::FitOptions fitOptions_;
    device::EDPutToken<mkfitdev::TrackHitStatesDeviceCollection> hitStatesToken_;
    ::mkfitdev::handoff::CandCutSel sel_;
    edm::EDGetTokenT<edmNew::DetSetVector<SiPixelCluster>> clusterCollToken_;
    bool soaRows_ = false;  // pixelSoA set: mkFit pixel rows = pixel rechit SoA rows
    device::EDGetToken<reco::TrackingRecHitsSoACollection> pixelSoAToken_;
    device::ESGetToken<::mkfitdev::cpe::CpeESData<Device>, PixelCPEFastParamsRecord> cpeToken_;
    bool clusDevice_ = false, clusTracks_ = false;
    device::EDGetToken<SiPixelDigisSoACollection> digisToken_;
    device::EDGetToken<SiPixelClustersSoACollection> clustersSoAToken_;
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

DEFINE_FWK_ALPAKA_MODULE(MkFitAlpakaFitDeviceProducer);
