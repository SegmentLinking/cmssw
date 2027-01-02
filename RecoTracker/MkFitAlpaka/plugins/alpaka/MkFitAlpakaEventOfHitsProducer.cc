// Builds the device mkFit EventOfHits (HitSoA as the RecoTracker/MkFit hit converters, LayerOfHits binning) from the
// rechit SoAs; an event beyond the device build limits gets an empty product (nLayers == 0) and the building skips it.
// Without a pixel rechit SoA (pixelSoA empty, e.g. offline) its columns are filled from the legacy pixel rechits.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <alpaka/alpaka.hpp>

#include "CondFormats/DataRecord/interface/SiPixelQualityRcd.h"
#include "CondFormats/SiPixelObjects/interface/SiPixelQuality.h"
#include "DataFormats/Common/interface/Handle.h"
#include "DataFormats/DetId/interface/DetId.h"
#include "DataFormats/Portable/interface/PortableHostCollection.h"
#include "DataFormats/TrackerCommon/interface/TrackerDetSide.h"
#include "DataFormats/TrackerCommon/interface/TrackerTopology.h"
#include "DataFormats/TrackingRecHit/interface/TrackingRecHit.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "FWCore/Utilities/interface/ReusableObjectHolder.h"
#include "Geometry/Records/interface/TrackerDigiGeometryRecord.h"
#include "Geometry/TrackerGeometryBuilder/interface/TrackerGeometry.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/Event.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EventSetup.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/global/EDProducer.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/MakerMacros.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "RecoTracker/MkFit/interface/MkFitClusterIndexToHit.h"
#include "RecoTracker/MkFit/interface/MkFitGeometry.h"
#include "RecoTracker/MkFit/interface/MkFitSeedWrapper.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESConfig.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/DeviceHitInput.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/DeviceHitRawSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/EventOfHitsSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/HitModuleTableESData.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/HitSoA.h"
#include "RecoTracker/MkFitCore/interface/HitStructures.h"
#include "RecoTracker/Record/interface/TrackerRecoGeometryRecord.h"

#include "DataFormats/Phase2TrackerCluster/interface/Phase2TrackerCluster1D.h"
#include "DataFormats/SiPixelCluster/interface/SiPixelCluster.h"
#include "DataFormats/TrackerRecHit2D/interface/SiPixelRecHitCollection.h"
#include "DataFormats/TrackingRecHitSoA/interface/alpaka/TrackingRecHitsSoACollection.h"
#include "DataFormats/TrackingRecHitSoA/interface/TrackingRecHitsHost.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EDGetToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EDPutToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/ESGetToken.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "HeterogeneousCore/AlpakaInterface/interface/moveToDeviceAsync.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/Backend.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/EventOfHitsProduct.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESData.h"
#include "RecoTracker/MkFitAlpaka/interface/EventOfHitsProduct.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/alpaka/DeviceHitsBuild.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/alpaka/EventOfHitsBuild.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/LayerAxes.h"
#include "RecoTracker/MkFitAlpaka/interface/othits/alpaka/OTRecHitDeviceCollection.h"

#include "MkFitAlpakaReleaseOrder.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  class MkFitAlpakaEventOfHitsProducer : public global::EDProducer<> {
  public:
    explicit MkFitAlpakaEventOfHitsProducer(edm::ParameterSet const& iConfig)
        : EDProducer<>(iConfig),
          productToken_{produces()},
          queueToken_{produces("queue")},
          usePixelQualityDB_{iConfig.getParameter<bool>("usePixelQualityDB")},
          produceIndexToHit_{iConfig.getParameter<bool>("producePixelIndexToHit")},
          produceSrcRows_{iConfig.getParameter<bool>("producePixelSrcRows")} {
      if (produceIndexToHit_)
        indexToHitToken_ = produces("pixelIndexToHit");
      if (produceSrcRows_)
        srcRowsToken_ = produces("pixelSrcRows");
      if (auto const& pixelSoATag = iConfig.getParameter<edm::InputTag>("pixelSoA"); !pixelSoATag.label().empty()) {
        pixelSoAToken_ = consumes(pixelSoATag);
        pixelSoADeviceToken_ = consumes(pixelSoATag);
      }
      pixelRecHitsToken_ = consumes(iConfig.getParameter<edm::InputTag>("pixelRecHits"));
      // OT rows from the device OT rechit SoA (no legacy OT rechits read)
      otSoAToken_ = consumes(iConfig.getParameter<edm::InputTag>("otSoA"));
      if (auto const& otSoAQueueTag = iConfig.getParameter<edm::InputTag>("otSoAQueue"); !otSoAQueueTag.label().empty())
        otSoAQueueToken_ = consumes(otSoAQueueTag);
      pixelClustersToken_ = consumes(iConfig.getParameter<edm::InputTag>("pixelClusters"));
      // consumed for scheduling only: the EventOfHits is made once the building's seeds exist; nothing reads the seeds
      if (auto const& seedsTag = iConfig.getParameter<edm::InputTag>("seeds"); !seedsTag.label().empty())
        seedsToken_ = consumes(seedsTag);
      otClustersToken_ = consumes(iConfig.getParameter<edm::InputTag>("otClusters"));
      moduleTableToken_ = esConsumes(edm::ESInputTag("", iConfig.getParameter<std::string>("moduleTable")));
      esHostToken_ = esConsumes(iConfig.getParameter<edm::ESInputTag>("esData"));
      if (usePixelQualityDB_) {
        mkFitGeomToken_ = esConsumes();
        pixelQualityToken_ = esConsumes();
        geomToken_ = esConsumes();
      }
    }

    static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
      edm::ParameterSetDescription desc;
      desc.add("usePixelQualityDB", true)
          ->setComment("Use SiPixelQuality DB information (as MkFitEventOfHitsProducer)");
      desc.add("esData", edm::ESInputTag{"", ""})
          ->setComment("MkFitAlpakaESProducer ComponentName (the static layer table, q axes)");
      desc.add("pixelSoA", edm::InputTag{"hltPhase2SiPixelRecHitsSoA"})
          ->setComment("pixel rechit SoA; empty: its columns are filled from the legacy pixel rechits");
      desc.add("pixelRecHits", edm::InputTag{"hltSiPixelRecHits"})
          ->setComment("legacy pixel rechits (cluster key -> SoA row, legacy cluster sizes)");
      desc.add("otSoA", edm::InputTag{"hltMkFitAlpakaOTRecHits"})
          ->setComment("device OT rechit SoA (MkFitAlpakaOTRecHitsProducer): the OT rows of the hits");
      desc.add("otSoAQueue", edm::InputTag{""})
          ->setComment("the OT SoA's allocation queue (instance 'queue'), set when the SoA is deleted early");
      desc.add("pixelClusters", edm::InputTag{"hltSiPixelClusters"})
          ->setComment("legacy pixel clusters of the rechits (indexed by key, as convertHits)");
      desc.add("otClusters", edm::InputTag{"hltSiPhase2Clusters"})->setComment("OT clusters of the rechits");
      desc.add("seeds", edm::InputTag{""})
          ->setComment(
              "scheduling only: the EventOfHits is built once the building's seeds exist, so it lives only "
              "through the building and the fit (deleted early)");
      desc.add<std::string>("moduleTable", "MkFitAlpakaHitModuleTable")
          ->setComment("ComponentName of the MkFitAlpakaEventOfHitsModuleTableESProducer product (per-module table)");
      desc.add("producePixelIndexToHit", false)
          ->setComment(
              "also put the pixel MkFitClusterIndexToHit ('pixelIndexToHit'), filled in the "
              "same pass over the legacy rechits as convertHits");
      desc.add("producePixelSrcRows", false)
          ->setComment(
              "also put the pixel cluster key -> pixel rechit SoA row map ('pixelSrcRows', host vector), read by the "
              "device LST input");
      descriptions.addWithDefaultLabel(desc);
    }

    void produce(edm::StreamID, device::Event& iEvent, device::EventSetup const& iSetup) const override {
      // dead regions as MkFitEventOfHitsProducer (pixel quality part)
      std::vector<::mkfitdev::DeadRegionDev> deads;
      if (usePixelQualityDB_) {
        const auto& mkFitGeom = iSetup.getData(mkFitGeomToken_);
        const auto& trackerGeom = iSetup.getData(geomToken_);
        for (const auto& badModule : iSetup.getData(pixelQualityToken_).getBadComponentList()) {
          if (badModule.errorType != 0)
            continue;
          const DetId detid(badModule.DetID);
          const auto& surf = trackerGeom.idToDet(detid)->surface();
          const bool isBarrel = mkFitGeom.topology()->side(detid) == static_cast<unsigned>(TrackerDetSide::Barrel);
          const auto& q = isBarrel ? surf.zSpan() : surf.rSpan();
          deads.push_back(
              {surf.phiSpan().first, surf.phiSpan().second, q.first, q.second, mkFitGeom.mkFitLayerNumber(detid)});
        }
      }

      // raw host rows of the pixel hits (the OT rows come from the device OT rechit SoA)
      uint32_t nPix = 0, nStr = 0;
      std::optional<::mkfitdev::DeviceHitRawHostCollection> raw;
      std::optional<::reco::TrackingRecHitHost> legacySoA;   // columns of the legacy pixel rechits
      const ::reco::TrackingRecHitHost* pixelSoA = nullptr;  // legacySoA or the pixel rechit SoA
      {
        const auto& pixRH = iEvent.get(pixelRecHitsToken_);
        nPix = wrapperRows(pixRH);
        // one rechit per OT cluster in cluster-key order (Phase2TrackerRecHits): converter rows = OT clusters
        nStr = iEvent.get(otClustersToken_).dataSize();
        raw.emplace(iEvent.queue(), int32_t(nPix));
        if (pixelSoAToken_.isUninitialized())
          pixelSoA = &legacySoA.emplace(iEvent.queue(), nPix, 0);
        else
          pixelSoA = &iEvent.get(pixelSoAToken_);
        std::optional<MkFitClusterIndexToHit> indexToHit;
        if (produceIndexToHit_)
          indexToHit.emplace();
        fillRaw(*pixelSoA,
                legacySoA ? std::optional(legacySoA->view().trackingHits()) : std::nullopt,
                pixRH,
                iEvent.getHandle(pixelClustersToken_),
                nPix,
                raw->view(),
                indexToHit ? &indexToHit->hits() : nullptr);
        if (indexToHit)
          iEvent.emplace(indexToHitToken_, std::move(*indexToHit));
        if (produceSrcRows_) {
          const uint32_t* srcRow = raw->const_view().metadata().addressOf_srcRow();
          iEvent.emplace(srcRowsToken_, std::vector<uint32_t>(srcRow, srcRow + nPix));
        }
      }
      const auto axes = layerAxisInputsES(iSetup.getData(esHostToken_));
      const uint32_t nHits = nPix + nStr, nLayers = axes.size(), nBins = ::mkfitdev::totalBins(axes);
      mkfitdev::EventOfHitsDeviceCollection product = makeProduct(iEvent.queue(), nHits, nLayers, nBins);
      fillFromDeviceInputs(iEvent, iSetup, product, std::move(legacySoA), std::move(*raw), nPix, nStr, axes);
      if (!otSoAQueueToken_.isUninitialized())
        mkfitdev::orderReleaseAfterReads(iEvent.queue(), iEvent.get(otSoAQueueToken_));
      // the EventOfHits is deleted early: its last reader orders this queue after its reads
      iEvent.emplace(queueToken_, mkfitdev::queueHandle(iEvent.queue()));
      if (!mkfitdev::hits::runBuildEventOfHits(iEvent.queue(), nHits, product, deads)) {
        skipEvent(iEvent, nHits);
        return;
      }
      iEvent.emplace(productToken_, std::move(product));
    }

  private:
    // convertHits row count: max(last hit's cluster key + 1, dataSize()), 0 for an empty collection
    template <typename THits>
    static uint32_t wrapperRows(THits const& hits) {
      if (hits.empty())
        return 0;
      return std::max<uint32_t>(hits.data().back().firstClusterRef().index() + 1, hits.dataSize());
    }

    // Host part of the device hit input per legacy pixel cluster key: the SoA row and the legacy cluster sizes. With
    // legacyHits (the hits of soa) the row is the cluster key and the columns are filled from the legacy rechit.
    static void fillRaw(::reco::TrackingRecHitHost const& soa,
                        std::optional<::reco::TrackingRecHitView> legacyHits,
                        SiPixelRecHitCollection const& pixRH,
                        edm::Handle<SiPixelClusterCollectionNew> const& pixCluH,
                        uint32_t nPix,
                        ::mkfitdev::DeviceHitRawSoA::View rawView,
                        std::vector<TrackingRecHit const*>* indexToHit) {
      const auto& pixClu = *pixCluH;
      uint32_t* src = rawView.metadata().addressOf_srcRow();
      for (uint32_t i = 0; i < nPix; ++i)
        src[i] = ::mkfitdev::kNoHit;
      const auto soaHits = soa.const_view().trackingHits();
      const auto soaModules = soa.const_view().hitModules();
      uint32_t* spans = rawView.metadata().addressOf_spans();
      // MkFitClusterIndexToHit as convertHits: max(last hit's key + 1, dataSize()) entries, each hit at its key
      if (indexToHit && !pixRH.empty())
        indexToHit->resize(nPix, nullptr);
      for (const auto& ds : pixRH) {
        if (ds.empty())
          continue;
        const uint32_t gind = ds.begin()->det()->index();
        for (const auto& hit : ds) {
          const auto ref = hit.firstClusterRef();
          if (ref.id() != pixCluH.id())  // convertHits reads the cluster by key from the collection of the hits' refs
            throw cms::Exception("MkFitAlpakaEventOfHits") << "pixelClusters is not the collection of the rechits";
          const uint32_t key = ref.index();
          // the rows are sized from the last hit's key (wrapperRows); convertHits resizes for a larger key, here it
          // would write past the rows
          if (key >= nPix)
            throw cms::Exception("MkFitAlpakaEventOfHits")
                << "pixel cluster key " << key << " is not below " << nPix
                << " (last rechit's key + 1 or the rechit count): the rechits are not in cluster-key order";
          const auto& clu = pixClu.data()[key];
          const float lx = hit.localPosition().x(), ly = hit.localPosition().y();
          uint32_t row = key;
          if (legacyHits) {
            auto columns = (*legacyHits)[key];
            columns.xLocal() = lx;
            columns.yLocal() = ly;
            columns.xerrLocal() = hit.localPositionError().xx();
            columns.yerrLocal() = hit.localPositionError().yy();
            columns.detectorIndex() = gind;
          } else {
            // the legacy rechit is a copy of the SoA row that the cluster names
            row = soaModules[gind].moduleStart() + clu.originalId();
            if (clu.originalId() == SiPixelCluster::invalidClusterId || row >= soaModules[gind + 1].moduleStart() ||
                soaHits[row].xLocal() != lx || soaHits[row].yLocal() != ly)
              throw cms::Exception("MkFitAlpakaEventOfHits")
                  << "pixel cluster key " << key << " (det index " << gind << ", originalId " << clu.originalId()
                  << ") does not name its row of the pixel rechit SoA";
          }
          src[key] = row;
          spans[key] = uint32_t(clu.sizeX()) | (uint32_t(clu.sizeY()) << ::mkfitdev::kSpanYShift);
          if (indexToHit)
            (*indexToHit)[key] = &hit;
        }
      }
    }

    static void setRaw(mkfitdev::hits::DeviceHitInputs& in, ::mkfitdev::DeviceHitRawSoA::ConstView rawView) {
      const auto columns = rawView.metadata();
      in.srcRow = columns.addressOf_srcRow();
      in.spans = columns.addressOf_spans();
    }

    // OT rows straight from the device OT rechit SoA (device memory; row = OT cluster key)
    void setOT(device::Event& iEvent, mkfitdev::hits::DeviceHitInputs& in) const {
      const auto otColumns = iEvent.get(otSoAToken_).const_view().metadata();
      if (static_cast<uint32_t>(otColumns.size()) < in.nStrip)
        throw cms::Exception("MkFitAlpakaEventOfHits") << "OT rechit SoA has fewer rows than OT clusters";
      in.otModule = otColumns.addressOf_module();
      in.otSize = otColumns.addressOf_clustSize();
      in.otLx = otColumns.addressOf_lx();
      in.otLy = otColumns.addressOf_ly();
      in.otExx = otColumns.addressOf_exx();
      in.otEyy = otColumns.addressOf_eyy();
    }

    void fillFromDeviceInputs(device::Event& iEvent,
                              device::EventSetup const& iSetup,
                              mkfitdev::EventOfHitsDeviceCollection& product,
                              std::optional<::reco::TrackingRecHitHost> legacySoA,
                              ::mkfitdev::DeviceHitRawHostCollection raw,
                              uint32_t nPix,
                              uint32_t nStr,
                              std::vector<::mkfitdev::LayerAxisInput> const& axes) const {
      auto& queue = iEvent.queue();
      // per-module table: the ES product (one device copy per IOV)
      const ::mkfitdev::HitModuleDev* moduleTable = iSetup.getData(moduleTableToken_).data();
      std::optional<reco::TrackingRecHitsSoACollection> legacyPixels;
      if (legacySoA)
        legacyPixels.emplace(cms::alpakatools::moveToDeviceAsync(queue, std::move(*legacySoA)));
      const auto soaView = (legacyPixels ? *legacyPixels : iEvent.get(pixelSoADeviceToken_)).const_view();
      const auto hitsView = soaView.trackingHits();
      const auto hitColumns = hitsView.metadata();  // refers to hitsView: keep the view alive
      mkfitdev::hits::DeviceHitInputs in{};
      in.nPixel = nPix;
      in.nStrip = nStr;
      in.xLocal = hitColumns.addressOf_xLocal();
      in.yLocal = hitColumns.addressOf_yLocal();
      in.xerrLocal = hitColumns.addressOf_xerrLocal();
      in.yerrLocal = hitColumns.addressOf_yerrLocal();
      in.detectorIndex = hitColumns.addressOf_detectorIndex();
      in.modules = moduleTable;
      const auto rawD = cms::alpakatools::moveToDeviceAsync(queue, std::move(raw));
      setRaw(in, rawD.const_view());
      setOT(iEvent, in);
      copyLayers(queue, product, nPix, axes);
      mkfitdev::hits::runFillHitsFromDeviceInputs(queue, in, product.view().hits());
    }

    // layers block: filled on the host, copied alone
    static void copyLayers(Queue& queue,
                           mkfitdev::EventOfHitsDeviceCollection& product,
                           uint32_t nPix,
                           std::vector<::mkfitdev::LayerAxisInput> const& axes) {
      auto pLayers = product.view().layers();
      // staged in a host LayerSoA alone (the block has the same layout)
      PortableHostCollection<::mkfitdev::LayerSoA> staging(queue, pLayers.metadata().size());
      ::mkfitdev::fillLayers(axes, nPix, staging.view());
      auto* layersBegin = reinterpret_cast<std::byte*>(pLayers.metadata().addressOf_qRMin());
      const auto nBytes = ::mkfitdev::LayerSoA::computeDataSize(pLayers.metadata().size());
      alpaka::memcpy(
          queue, cms::alpakatools::make_device_view(alpaka::getDev(queue), layersBegin, nBytes), staging.buffer());
    }

    // Static layer table inputs from the ES product (filled from the same LayerOfHits::Initializator per layer,
    // esFill.cc), no per-event TrackerInfo walk; the axis types are MkFitCore's.
    static_assert(std::is_same_v<::mkfitdev::AxisPhi, mkfit::LayerOfHits::axis_phi_t>);
    static_assert(std::is_same_v<::mkfitdev::AxisQ, mkfit::LayerOfHits::axis_eta_t>);
    static std::vector<::mkfitdev::LayerAxisInput> layerAxisInputsES(::mkfitdev::ESDataHost const& es) {
      const auto layers = es.layers->const_view();
      std::vector<::mkfitdev::LayerAxisInput> inputs;
      inputs.reserve(layers.metadata().size());
      for (int il = 0; il < layers.metadata().size(); ++il)
        inputs.push_back({layers[il].q_min(),
                          layers[il].q_max(),
                          layers[il].n_q(),
                          layers[il].layer_type() == static_cast<int>(::mkfitdev::LayerType::Barrel),
                          layers[il].is_pixel()});
      return inputs;
    }

    // An event with more hits than the device build can index is not built (no exception at event time): it gets the
    // empty product (nLayers == 0) and the downstream device modules skip mkFit for it.
    void skipEvent(device::Event& iEvent, uint32_t nHits) const {
      edm::LogWarning("MkFitAlpakaEventOfHits")
          << "event " << iEvent.id().event() << ": device EventOfHits not built (" << nHits
          << " hits exceed the device build limit); mkFit is skipped for this event";
      iEvent.emplace(productToken_, mkfitdev::EventOfHitsDeviceCollection(iEvent.queue(), 0, 0, 0, 0));
    }

    // The CPU backends keep the memory for later events: a block this large goes back to the system when it is freed. The
    // GPU backends have the caching allocator.
    mkfitdev::EventOfHitsDeviceCollection makeProduct(Queue& queue, int nHits, int nLayers, int nBins) const {
      if constexpr (mkfitdev::kCpuBackend) {
        using Collection = mkfitdev::EventOfHitsDeviceCollection::Collection;
        auto blocks = blocks_.makeOrGet([&queue] { return new Collection(queue, 0, 0, 0, 0); });
        auto const& view = blocks->const_view();
        if (view.hits().metadata().size() < nHits || view.layers().metadata().size() != nLayers ||
            view.bins().metadata().size() != nBins) {
          const int capacity = nHits + nHits / 4;
          *blocks = Collection(queue, capacity, nLayers, capacity, nBins);
        }
        return mkfitdev::EventOfHitsDeviceCollection(std::move(blocks));
      } else {
        return mkfitdev::EventOfHitsDeviceCollection(queue, nHits, nLayers, nHits, nBins);
      }
    }

    // event data
    edm::EDGetTokenT<::reco::TrackingRecHitHost> pixelSoAToken_;
    device::EDGetToken<reco::TrackingRecHitsSoACollection> pixelSoADeviceToken_;
    edm::EDGetTokenT<SiPixelRecHitCollection> pixelRecHitsToken_;
    device::EDGetToken<mkfitdev::OTRecHitDeviceCollection> otSoAToken_;
    edm::EDGetTokenT<unsigned long long> otSoAQueueToken_;
    edm::EDGetTokenT<SiPixelClusterCollectionNew> pixelClustersToken_;
    edm::EDGetTokenT<Phase2TrackerCluster1DCollectionNew> otClustersToken_;
    edm::EDGetTokenT<MkFitSeedWrapper> seedsToken_;
    // event setup
    edm::ESGetToken<::mkfitdev::ESDataHost, TrackerRecoGeometryRecord> esHostToken_;
    device::ESGetToken<::mkfitdev::HitModuleTableESData<Device>, TrackerRecoGeometryRecord> moduleTableToken_;
    edm::ESGetToken<MkFitGeometry, TrackerRecoGeometryRecord> mkFitGeomToken_;
    edm::ESGetToken<SiPixelQuality, SiPixelQualityRcd> pixelQualityToken_;
    edm::ESGetToken<TrackerGeometry, TrackerDigiGeometryRecord> geomToken_;
    // products
    const device::EDPutToken<mkfitdev::EventOfHitsDeviceCollection> productToken_;
    const edm::EDPutTokenT<unsigned long long> queueToken_;
    edm::EDPutTokenT<MkFitClusterIndexToHit> indexToHitToken_;
    // configuration
    const bool usePixelQualityDB_;
    const bool produceIndexToHit_;
    const bool produceSrcRows_;
    edm::EDPutTokenT<std::vector<uint32_t>> srcRowsToken_;
    // the collections of the CPU backends between events
    mutable edm::ReusableObjectHolder<mkfitdev::EventOfHitsDeviceCollection::Collection> blocks_;
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

DEFINE_FWK_ALPAKA_MODULE(MkFitAlpakaEventOfHitsProducer);
