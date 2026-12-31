#ifndef RecoTracker_MkFitAlpaka_plugins_alpaka_MkFitAlpakaClusterCpe_h
#define RecoTracker_MkFitAlpaka_plugins_alpaka_MkFitAlpakaClusterCpe_h

// The cluster quantities of the device PixelCPEGeneric (ClusterCpe) per mkFit pixel row, for the device fits that refit
// pixel hits with the track angles: the final fit (MkFitAlpakaFitDeviceProducer) and the LST seed fit of the build module
// (MkFitAlpakaBuildProducer, deviceSeeds). The mkFit pixel row is the legacy cluster key (convertHits), or, with the
// EventOfHits' pixelRowsFromSoA, the pixel rechit SoA row of the cluster (moduleStart[module] + originalId).

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

#include <alpaka/alpaka.hpp>

#include "DataFormats/Common/interface/DetSetVectorNew.h"
#include "DataFormats/SiPixelCluster/interface/SiPixelCluster.h"
#include "DataFormats/SiPixelClusterSoA/interface/alpaka/SiPixelClustersSoACollection.h"
#include "DataFormats/SiPixelDigiSoA/interface/alpaka/SiPixelDigisSoACollection.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/Backend.h"
#include "RecoTracker/MkFitAlpaka/interface/fit/CpeESData.h"
#include "RecoTracker/MkFitAlpaka/interface/fit/CpeGeneric.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/engine/FitHandoff.h"

namespace mkfitdev::cpe {

  // PixelCPEGenericBase::collect_edge_charges without truncation (menu TruncatePixelCharge = False) + charge.
  inline ClusterCpe clusterCpe(SiPixelCluster const& cl, int module) {
    ClusterCpe cpe{};
    cpe.module = module;
    cpe.edges.minRow = cl.minPixelRow();
    cpe.edges.maxRow = cl.maxPixelRow();
    cpe.edges.minCol = cl.minPixelCol();
    cpe.edges.maxCol = cl.maxPixelCol();
    for (int k = 0; k < cl.size(); ++k) {
      const auto px = cl.pixel(k);
      const int row = px.x, col = px.y, adc = px.adc;
      if (row == cpe.edges.minRow)
        cpe.edges.qfX += adc;
      if (row == cpe.edges.maxRow)
        cpe.edges.qlX += adc;
      if (col == cpe.edges.minCol)
        cpe.edges.qfY += adc;
      if (col == cpe.edges.maxCol)
        cpe.edges.qlY += adc;
    }
    cpe.charge = cl.charge();
    return cpe;
  }

  // CPE module of a pixel detId; a module unknown to the CPE tables is an error, as on the host
  inline int cpeModule(CpeTablesHost const& tables, uint32_t detId) {
    auto it = tables.rawToModule.find(detId);
    if (it == tables.rawToModule.end())
      throw cms::Exception("MkFitAlpakaFitCpe") << "pixel module " << detId << " is not in the CPE tables";
    return it->second;
  }

  // clusterCpe() per mkFit pixel row (= legacy cluster key, as convertHits; with moduleStart, host memory: the pixel
  // rechit SoA row moduleStart[module] + originalId) with need[row] != 0 (every row when need is empty); needed rows
  // without a cluster (no hit) get module -1, the other rows are untouched
  inline void fillClusterCpe(edmNew::DetSetVector<SiPixelCluster> const& dsv,
                             CpeTablesHost const& tables,
                             uint32_t nPix,
                             ClusterCpe* out,
                             std::vector<uint8_t> const& need = {},
                             const uint32_t* moduleStart = nullptr) {
    const bool all = need.empty();
    auto const& data = dsv.data();
    const SiPixelCluster* base = data.data();
    if (moduleStart) {  // SoA rows: a row without a cluster has no CPE
      for (uint32_t i = 0; i < nPix; ++i)
        if (all || need[i]) {
          out[i] = ClusterCpe{};
          out[i].module = -1;
        }
    }
    for (auto const& ds : dsv) {
      int mod = -2;  // looked up on the first filled cluster of the module
      for (auto const& cl : ds) {
        uint32_t row = &cl - base;
        if (moduleStart) {
          if (mod == -2)
            mod = cpeModule(tables, ds.detId());
          if (cl.originalId() == SiPixelCluster::invalidClusterId)
            continue;
          row = moduleStart[mod] + cl.originalId();
        }
        if (row >= nPix || !(all || need[row]))
          continue;
        if (mod == -2)
          mod = cpeModule(tables, ds.detId());
        out[row] = clusterCpe(cl, mod);
      }
    }
    if (moduleStart)
      return;
    for (uint32_t i = data.size(); i < nPix; ++i)
      if (all || need[i]) {
        out[i] = ClusterCpe{};
        out[i].module = -1;
      }
  }

  // Device mode: per mkFit pixel row the SoA module index and the SoA cluster id (SiPixelCluster::originalId).
  // Returns false if a cluster has no originalId (persisted clusters): the caller falls back to the host computation.
  inline bool fillClusterRefs(edmNew::DetSetVector<SiPixelCluster> const& dsv,
                              CpeTablesHost const& tables,
                              uint32_t nPix,
                              ::mkfitdev::handoff::ClusterRef* out) {
    auto const& data = dsv.data();
    const SiPixelCluster* base = data.data();
    for (auto const& ds : dsv) {
      const int mod = cpeModule(tables, ds.detId());
      for (auto const& cl : ds) {
        const uint32_t key = &cl - base;
        if (cl.originalId() == SiPixelCluster::invalidClusterId)
          return false;
        if (key < nPix)
          out[key] = ::mkfitdev::handoff::ClusterRef{mod, int32_t(cl.originalId())};
      }
    }
    for (uint32_t i = data.size(); i < nPix; ++i)
      out[i] = ::mkfitdev::handoff::ClusterRef{-1, 0};
    return true;
  }

}  // namespace mkfitdev::cpe

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::cpe {

  // ClusterCpe per mkFit pixel row [0, nPix) for the device fits; rows = the array the kernels read (device memory, or
  // the host buffer on CPU backends). The buffers are released in queue order.
  struct ClusterCpeRows {
    std::optional<cms::alpakatools::host_buffer<::mkfitdev::cpe::ClusterCpe[]>> host;
    std::optional<cms::alpakatools::device_buffer<Device, ::mkfitdev::cpe::ClusterCpe[]>> device;
    std::optional<cms::alpakatools::device_buffer<Device, ::mkfitdev::handoff::ClusterCpeCounters>> counters;
    const ::mkfitdev::cpe::ClusterCpe* rows = nullptr;
  };

  // The mkFit pixel rows in pixel rechit SoA order (the EventOfHits' pixelRowsFromSoA): the SoA's moduleStart [modules +
  // 1] and detectorIndex [rows] columns (device memory; host memory on CPU backends).
  struct SoARows {
    const uint32_t* moduleStart = nullptr;
    const uint16_t* detectorIndex = nullptr;
  };

  // need (CPU backends): the host values of the rows with need[row] != 0 only; else onDevice: from the device digi and
  // cluster SoA (digis, clusters; falls back to the host values of every row if a cluster has no originalId); else the
  // host values of every row. soa (rows in pixel rechit SoA order): onDevice takes the rows' (module, cluster)
  // references from the SoA on the device (dsv unused, may be null); the host values (CPU backends only) map the legacy
  // clusters to their SoA rows. Asynchronous in `queue` (counters: the device consistency counters of the SoA mode).
  inline ClusterCpeRows prepareClusterCpe(Queue& queue,
                                          ::mkfitdev::cpe::CpeTablesHost const& tables,
                                          edmNew::DetSetVector<SiPixelCluster> const* dsv,
                                          uint32_t nPix,
                                          std::vector<uint8_t> const* need,
                                          bool onDevice,
                                          SiPixelDigisSoACollection const* digis,
                                          SiPixelClustersSoACollection const* clusters,
                                          SoARows const* soa = nullptr) {
    ClusterCpeRows out;
    const uint32_t nAlloc = std::max<uint32_t>(nPix, 1);
    // the host fills with SoA rows read moduleStart on the host: CPU backends only
    const uint32_t* hostModuleStart = nullptr;
    if (soa) {
      if constexpr (::ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::kCpuBackend)
        hostModuleStart = soa->moduleStart;
      else if (!onDevice || need)
        throw cms::Exception("Configuration")
            << "prepareClusterCpe: pixel rows in pixel rechit SoA order need the device cluster source on a GPU";
    }
    if ((need || !onDevice || !soa) && dsv == nullptr)
      throw cms::Exception("LogicError") << "prepareClusterCpe: the host cluster quantities need the legacy clusters";
    if (need) {  // CPU backends: the blocking queue has completed the work that set `need`
      out.host.emplace(cms::alpakatools::make_host_buffer<::mkfitdev::cpe::ClusterCpe[]>(queue, nAlloc));
      ::mkfitdev::cpe::fillClusterCpe(*dsv, tables, nPix, out.host->data(), *need, hostModuleStart);
    }
    std::optional<cms::alpakatools::host_buffer<::mkfitdev::handoff::ClusterRef[]>> hRefs;
    if (onDevice && !soa) {
      hRefs.emplace(cms::alpakatools::make_host_buffer<::mkfitdev::handoff::ClusterRef[]>(queue, nAlloc));
      onDevice = ::mkfitdev::cpe::fillClusterRefs(*dsv, tables, nPix, hRefs->data());
    }
    if (!onDevice && !need) {
      out.host.emplace(cms::alpakatools::make_host_buffer<::mkfitdev::cpe::ClusterCpe[]>(queue, nAlloc));
      ::mkfitdev::cpe::fillClusterCpe(*dsv, tables, nPix, out.host->data(), {}, hostModuleStart);
    }
    if (onDevice) {
      out.device.emplace(cms::alpakatools::make_device_buffer<::mkfitdev::cpe::ClusterCpe[]>(queue, nAlloc));
      auto dRefs = cms::alpakatools::make_device_buffer<::mkfitdev::handoff::ClusterRef[]>(queue, nAlloc);
      if (soa)
        ::ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::handoff::buildClusterRefsFromHits(
            queue, soa->detectorIndex, soa->moduleStart, nPix, dRefs.data());
      else
        alpaka::memcpy(queue, dRefs, *hRefs);
      out.counters.emplace(cms::alpakatools::make_device_buffer<::mkfitdev::handoff::ClusterCpeCounters>(queue));
      alpaka::memset(queue, *out.counters, 0);
      ::ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::handoff::buildClusterCpe(queue,
                                                                         digis->const_view(),
                                                                         digis->nDigis(),
                                                                         clusters->const_view(),
                                                                         clusters->nClusters(),
                                                                         dRefs.data(),
                                                                         nPix,
                                                                         out.device->data(),
                                                                         out.counters->data());
      out.rows = out.device->data();
    } else if constexpr (::ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::kCpuBackend) {
      out.rows = out.host->data();
    } else {
      out.device.emplace(cms::alpakatools::make_device_buffer<::mkfitdev::cpe::ClusterCpe[]>(queue, nAlloc));
      alpaka::memcpy(queue, *out.device, *out.host);
      out.rows = out.device->data();
    }
    return out;
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::cpe

#endif
