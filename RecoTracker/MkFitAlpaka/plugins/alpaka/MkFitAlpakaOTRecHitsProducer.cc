// Phase-2 OT rechits of the device mkFit hit input from the OT clusters: a kernel applies Phase2StripCPE with per-IOV
// module constants taken from the CMSSW objects (MkFitAlpakaOTRecHitsKernels); one row per OT cluster key.
#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <alpaka/alpaka.hpp>

#include "DataFormats/Common/interface/DetSetVectorNew.h"
#include "DataFormats/Phase2TrackerCluster/interface/Phase2TrackerCluster1D.h"
#include "DataFormats/TrackerRecHit2D/interface/Phase2TrackerRecHit1D.h"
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
          queueToken_{produces("queue")} {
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
      iEvent.emplace(putToken_, std::move(product));
      // the SoA is deleted early: its reader orders this queue after its reads
      iEvent.emplace(queueToken_, mkfitdev::queueHandle(iEvent.queue()));
    }

  private:
    // CPU backends: the spans, then per cluster key the GeomDet index, size and first strip | column
    static void fillHost(Phase2TrackerCluster1DCollectionNew const& clusters,
                         CpeTable const& cpeTable,
                         uint32_t nClusters,
                         ::mkfitdev::OTRecHitSoA::View view,
                         std::vector<DetSetSpan>& spans) {
      fillSpans(clusters, *cpeTable.hostIndex, nClusters, spans);
      view.nHits() = nClusters;
      int32_t* moduleColumn = view.metadata().addressOf_module();
      uint16_t* clustSizeColumn = view.metadata().addressOf_clustSize();
      uint32_t* stripColumn = view.metadata().addressOf_strip();
      const auto* stored = clusters.data().data();
      for (const auto& span : spans) {
        const int32_t gind = span.tableIndex + cpeTable.firstIndex;
        for (uint32_t k = span.first; k < span.first + span.size; ++k) {
          moduleColumn[k] = gind;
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

    const edm::EDGetTokenT<Phase2TrackerCluster1DCollectionNew> clustersToken_;
    const device::ESGetToken<CpeTable, TkPhase2OTCPERecord> cpeTableToken_;
    const device::EDPutToken<mkfitdev::OTRecHitDeviceCollection> putToken_;
    const edm::EDPutTokenT<unsigned long long> queueToken_;
    edm::EDGetTokenT<MkFitSeedWrapper> seedsToken_;

    mutable std::atomic<bool> layoutChecked_{false};
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

DEFINE_FWK_ALPAKA_MODULE(MkFitAlpakaOTRecHitsProducer);
