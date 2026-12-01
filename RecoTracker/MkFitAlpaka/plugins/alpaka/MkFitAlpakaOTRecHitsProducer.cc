// Device OT rechits (Phase2StripCPE with per-IOV module constants from the CMSSW objects), one row per OT cluster key;
// produceCAHits also puts the CA OT layers' hits ('ca', 'caKeyStart'), replacing Phase2OTRecHitsSoAConverter.
#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <alpaka/alpaka.hpp>

#include "DataFormats/BeamSpot/interface/BeamSpot.h"
#include "DataFormats/Common/interface/DetSetVectorNew.h"
#include "DataFormats/Phase2TrackerCluster/interface/Phase2TrackerCluster1D.h"
#include "DataFormats/TrackerRecHit2D/interface/Phase2TrackerRecHit1D.h"
#include "DataFormats/TrackingRecHitSoA/interface/alpaka/TrackingRecHitsSoACollection.h"
#include "DataFormats/TrackingRecHitSoA/interface/TrackingRecHitsHost.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/ESInputTag.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EDPutToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/Event.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EventSetup.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/global/EDProducer.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/MakerMacros.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "RecoLocalTracker/Records/interface/TkPhase2OTCPERecord.h"
#include "RecoTracker/MkFit/interface/MkFitSeedWrapper.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/Backend.h"
#include "RecoTracker/MkFitAlpaka/interface/othits/alpaka/OTRecHitDeviceCollection.h"
#include "RecoTracker/MkFitAlpaka/interface/othits/OTCpeTableESData.h"
#include "RecoTracker/MkFitAlpaka/interface/othits/OTRecHitSoA.h"

#include "MkFitAlpakaOTCAHitsKernels.h"
#include "MkFitAlpakaOTRecHitsKernels.h"
#include "MkFitAlpakaReleaseOrder.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  namespace {
    // the SoA's strip word: first strip | column << 16
    uint32_t stripWord(Phase2TrackerCluster1D const& cluster) {
      return (cluster.firstStrip() & ::mkfitdev::kOTFirstStripMask) | (cluster.column() << ::mkfitdev::kOTColumnShift);
    }

    using CpeTable = ::mkfitdev::OTCpeTableESData<Device>;
    using DetSetSpan = ::mkfitdev::othits::OTDetSetSpan;
    // the device expansion reads the clusters as stored: two uint16 per cluster (checkClusterLayout, first event)
    static_assert(sizeof(Phase2TrackerCluster1D) == 2 * sizeof(uint16_t));
    static_assert(std::is_trivially_copyable_v<Phase2TrackerCluster1D>);

  }  // namespace

  class MkFitAlpakaOTRecHitsProducer : public global::EDProducer<> {
  public:
    explicit MkFitAlpakaOTRecHitsProducer(edm::ParameterSet const& iConfig)
        : EDProducer<>(iConfig),
          clustersToken_{consumes(iConfig.getParameter<edm::InputTag>("src"))},
          cpeTableToken_{esConsumes(edm::ESInputTag("", iConfig.getParameter<std::string>("cpeTable")))},
          putToken_{produces()},
          queueToken_{produces("queue")},
          caHits_{iConfig.getParameter<bool>("produceCAHits")} {
      if (caHits_) {
        beamSpotToken_ = consumes(iConfig.getParameter<edm::InputTag>("beamSpot"));
        pixelSoAToken_ = consumes(iConfig.getParameter<edm::InputTag>("pixelRecHitSoASource"));
        caPutToken_ = produces("ca");
        hitModuleStartPutToken_ = produces("ca");
        keyStartPutToken_ = produces("caKeyStart");
      }
      // consumed for scheduling only: the SoA is made once the building's seeds exist; nothing reads the seeds
      if (auto const& seedsTag = iConfig.getParameter<edm::InputTag>("seeds"); !seedsTag.label().empty())
        seedsToken_ = consumes(seedsTag);
    }

    static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
      edm::ParameterSetDescription desc;
      desc.add<edm::InputTag>("src", edm::InputTag("hltSiPhase2Clusters"))->setComment("Phase-2 OT clusters");
      desc.add<std::string>("cpeTable", "MkFitAlpakaOTCpeTable")
          ->setComment("ComponentName of the MkFitAlpakaOTCpeTableESProducer product (per-module table)");
      desc.add("seeds", edm::InputTag{""})
          ->setComment("scheduling only: the SoA is made once the building's seeds exist (it is deleted early)");
      desc.add<bool>("produceCAHits", false)
          ->setComment(
              "also put the CA OT layers' hit SoA + hitModuleStart (= Phase2OTRecHitsSoAConverter products, instance "
              "'ca')");
      desc.add<edm::InputTag>("beamSpot", edm::InputTag("hltOnlineBeamSpot"))->setComment("produceCAHits");
      desc.add<edm::InputTag>("pixelRecHitSoASource", edm::InputTag("hltPhase2SiPixelRecHitsSoA"))
          ->setComment("produceCAHits: pixel rechit SoA (host), for the pixel hit count");
      descriptions.addWithDefaultLabel(desc);
    }

    void produce(edm::StreamID, device::Event& iEvent, device::EventSetup const& iSetup) const override {
      const auto& clusters = iEvent.get(clustersToken_);
      const auto& cpeTable = iSetup.getData(cpeTableToken_);

      const uint32_t nClusters = clusters.dataSize();
      std::vector<DetSetSpan> spans;
      mkfitdev::OTRecHitDeviceCollection product(iEvent.queue(), std::max<int32_t>(int32_t(nClusters), 1));
      if constexpr (mkfitdev::kCpuBackend) {
        fillHost(clusters, cpeTable, nClusters, product.view(), spans);
      } else {
        // the host lists the detsets (one DetId-index lookup each); the raw clusters and the spans go to the device,
        // where one kernel expands module / size / strip per cluster key (the same integers as fillHost)
        auto& queue = iEvent.queue();
        fillSpans(clusters, *cpeTable.hostIndex, nClusters, spans);
        const uint32_t nSpans = spans.size();
        // one staging buffer and one device buffer: the stored clusters, then the spans
        static_assert(sizeof(Phase2TrackerCluster1D) % alignof(DetSetSpan) == 0);
        const size_t rawBytes = size_t(nClusters) * sizeof(Phase2TrackerCluster1D);
        const auto bytes = static_cast<uint32_t>(rawBytes + spans.size() * sizeof(DetSetSpan) + sizeof(DetSetSpan));
        auto hostBuffer = cms::alpakatools::make_host_buffer<std::byte[]>(queue, bytes);
        auto* hostRaw = reinterpret_cast<uint16_t*>(hostBuffer.data());
        if (nClusters > 0)
          std::memcpy(hostRaw, clusters.data().data(), rawBytes);
        std::copy(spans.begin(), spans.end(), reinterpret_cast<DetSetSpan*>(hostBuffer.data() + rawBytes));
        if (not layoutChecked_.load(std::memory_order_relaxed))
          checkClusterLayout(clusters, hostRaw, nClusters);
        auto deviceBuffer = cms::alpakatools::make_device_buffer<std::byte[]>(queue, bytes);
        alpaka::memcpy(queue, deviceBuffer, hostBuffer);
        mkfitdev::othits::runOTExpand(queue,
                                      product.view(),
                                      reinterpret_cast<DetSetSpan const*>(deviceBuffer.data() + rawBytes),
                                      nSpans,
                                      reinterpret_cast<uint16_t const*>(deviceBuffer.data()),
                                      cpeTable.data(),
                                      cpeTable.firstIndex,
                                      nClusters);
      }
      mkfitdev::othits::runOTCpe(iEvent.queue(), product.view(), cpeTable.data(), cpeTable.firstIndex, nClusters);
      if (caHits_)
        produceCA(iEvent, spans, cpeTable, nClusters, product);
      iEvent.emplace(putToken_, std::move(product));
      // the SoA is deleted early: its reader orders this queue after its reads
      iEvent.emplace(queueToken_, mkfitdev::queueHandle(iEvent.queue()));
    }

  private:
    // CPU backends: the spans, then per cluster key the GeomDet index, DetId, size and first strip | column
    static void fillHost(Phase2TrackerCluster1DCollectionNew const& clusters,
                         CpeTable const& cpeTable,
                         uint32_t nClusters,
                         ::mkfitdev::OTRecHitSoA::View view,
                         std::vector<DetSetSpan>& spans) {
      fillSpans(clusters, *cpeTable.hostIndex, nClusters, spans);
      view.nHits() = nClusters;
      int32_t* moduleColumn = view.metadata().addressOf_module();
      uint32_t* detIdColumn = view.metadata().addressOf_detId();
      uint16_t* clustSizeColumn = view.metadata().addressOf_clustSize();
      uint32_t* stripColumn = view.metadata().addressOf_strip();
      const auto* stored = clusters.data().data();
      for (const auto& span : spans) {
        const int32_t gind = span.tableIndex + cpeTable.firstIndex;
        const uint32_t detId = cpeTable.data()[span.tableIndex].detId;
        for (uint32_t k = span.first; k < span.first + span.size; ++k) {
          moduleColumn[k] = gind;
          detIdColumn[k] = detId;
          clustSizeColumn[k] = stored[k].size();
          stripColumn[k] = stripWord(stored[k]);
        }
      }
    }

    // the non-empty detsets (first cluster key, size, table index); every cluster key must be covered
    static void fillSpans(Phase2TrackerCluster1DCollectionNew const& clusters,
                          ::mkfitdev::OTCpeHostIndex const& hostIndex,
                          uint32_t nClusters,
                          std::vector<DetSetSpan>& spans) {
      spans.reserve(clusters.size());
      const auto* stored = clusters.data().data();
      uint32_t covered = 0;
      for (const auto& ds : clusters) {
        if (ds.empty())
          continue;
        const uint32_t id = ds.detId();
        const int32_t tableIndex = hostIndex.indexOf(id);
        if (tableIndex < 0)
          throw cms::Exception("MkFitAlpakaOTRecHits") << "OT cluster on DetId " << id << " without a CPE table entry";
        spans.push_back({uint32_t(&*ds.begin() - stored), uint32_t(ds.size()), tableIndex});
        covered += ds.size();
      }
      if (covered != nClusters)
        throw cms::Exception("MkFitAlpakaOTRecHits")
            << "OT clusters: detsets cover " << covered << " of " << nClusters << " keys";
    }

    // once per job: the device decode of the stored clusters equals the accessors (Phase2TrackerCluster1D layout)
    void checkClusterLayout(Phase2TrackerCluster1DCollectionNew const& clusters,
                            uint16_t const* raw,
                            uint32_t nClusters) const {
      if (nClusters == 0)
        return;
      const auto* stored = clusters.data().data();
      for (uint32_t k = 0; k < nClusters; ++k) {
        uint16_t size;
        uint32_t strip;
        ::mkfitdev::othits::decodeCluster(raw[2 * k], raw[2 * k + 1], size, strip);
        if (size != stored[k].size() || strip != stripWord(stored[k]))
          throw cms::Exception("MkFitAlpakaOTRecHits")
              << "Phase2TrackerCluster1D layout: the device decode differs from the accessors at key " << k;
      }
      layoutChecked_.store(true, std::memory_order_relaxed);
    }

    // CA OT layers: per-event P-module ranges on the host (from the cluster detset sizes), rows on the device
    void produceCA(device::Event& iEvent,
                   std::vector<DetSetSpan> const& spans,
                   CpeTable const& cpeTable,
                   uint32_t nClusters,
                   mkfitdev::OTRecHitDeviceCollection const& ot) const {
      auto& queue = iEvent.queue();
      const auto& bs = iEvent.get(beamSpotToken_);
      const int nPixelHits = iEvent.get(pixelSoAToken_).view().trackingHits().metadata().size();
      const uint32_t nP = cpeTable.hostIndex->nP;
      if (nP == 0)
        throw cms::Exception("MkFitAlpakaOTRecHits") << "no P module in the OT barrel";
      // hitStart[0..nP] (exclusive prefix of the P-module hit counts), keyStart[0..nP)
      auto hostStarts = cms::alpakatools::make_host_buffer<uint32_t[]>(queue, 2 * nP + 1);
      uint32_t* hitStart = hostStarts.data();
      uint32_t* keyStart = hostStarts.data() + nP + 1;
      std::fill(hitStart, hitStart + 2 * nP + 1, 0u);
      for (const auto& span : spans) {
        const int32_t offset = cpeTable.hostIndex->pOffset[span.tableIndex];
        if (offset < 0)
          continue;
        hitStart[offset + 1] = span.size;
        keyStart[offset] = span.first;
      }
      for (uint32_t i = 0; i < nP; ++i)
        hitStart[i + 1] += hitStart[i];
      const uint32_t nPHits = hitStart[nP];
      std::vector<uint32_t> hitModuleStart(nP + 1);
      for (uint32_t i = 0; i <= nP; ++i)
        hitModuleStart[i] = hitStart[i] + uint32_t(nPixelHits);
      reco::TrackingRecHitsSoACollection ca(queue, nPHits, nP);
      // moduleStart (nP + 1 entries) to the hitModules block
      auto modulesView = ca.view().hitModules();
      alpaka::memcpy(queue,
                     cms::alpakatools::make_device_view(
                         alpaka::getDev(queue), modulesView.metadata().addressOf_moduleStart(), nP + 1),
                     cms::alpakatools::make_host_view(hitModuleStart.data(), nP + 1));
      // hitStart / keyStart to the device (CPU backends: used in place)
      const uint32_t* starts = hostStarts.data();
      std::optional<cms::alpakatools::device_buffer<Device, uint32_t[]>> deviceStarts;
      if constexpr (!mkfitdev::kCpuBackend) {
        deviceStarts.emplace(cms::alpakatools::make_device_buffer<uint32_t[]>(queue, 2 * nP + 1));
        alpaka::memcpy(queue, *deviceStarts, hostStarts);
        starts = deviceStarts->data();
      }
      const mkfitdev::othits::CAHitsParams params{
          bs.x0(), bs.y0(), bs.z0(), cpeTable.firstIndex, nClusters, cpeTable.hostIndex->modulesInPixel};
      mkfitdev::othits::runOTCAHits(queue,
                                    ot.const_view(),
                                    alpaka::getPtrNative(cpeTable.pOffset),
                                    starts,
                                    starts + nP + 1,
                                    params,
                                    ca.view().trackingHits());
      iEvent.emplace(caPutToken_, std::move(ca));
      iEvent.emplace(hitModuleStartPutToken_, std::move(hitModuleStart));
      // first OT cluster key of every P module (CA row hitModuleStart[i] - nPixelHits + j <-> key keyStart[i] + j)
      iEvent.emplace(keyStartPutToken_, keyStart, keyStart + nP);
    }

    const edm::EDGetTokenT<Phase2TrackerCluster1DCollectionNew> clustersToken_;
    const device::ESGetToken<CpeTable, TkPhase2OTCPERecord> cpeTableToken_;
    const device::EDPutToken<mkfitdev::OTRecHitDeviceCollection> putToken_;
    const edm::EDPutTokenT<unsigned long long> queueToken_;
    edm::EDGetTokenT<MkFitSeedWrapper> seedsToken_;
    const bool caHits_;
    edm::EDGetTokenT<::reco::BeamSpot> beamSpotToken_;
    edm::EDGetTokenT<::reco::TrackingRecHitHost> pixelSoAToken_;
    device::EDPutToken<reco::TrackingRecHitsSoACollection> caPutToken_;
    edm::EDPutTokenT<std::vector<uint32_t>> hitModuleStartPutToken_;
    edm::EDPutTokenT<std::vector<uint32_t>> keyStartPutToken_;

    mutable std::atomic<bool> layoutChecked_{false};
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

DEFINE_FWK_ALPAKA_MODULE(MkFitAlpakaOTRecHitsProducer);
