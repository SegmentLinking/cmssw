#ifndef RecoTracker_MkFitAlpaka_interface_othits_OTCpeTableESData_h
#define RecoTracker_MkFitAlpaka_interface_othits_OTCpeTableESData_h

// ES product: the per-module table of the device OT rechits (OTCpeModule per OT GeomDet), built once per IOV of
// TkPhase2OTCPERecord by MkFitAlpakaOTCpeTableESProducer; host product + CopyToDevice below.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include <alpaka/alpaka.hpp>

#include "FWCore/Utilities/interface/Exception.h"
#include "HeterogeneousCore/AlpakaInterface/interface/CopyToDevice.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "RecoTracker/MkFitAlpaka/interface/othits/OTRecHitSoA.h"

namespace mkfitdev {

  // The part of the table that only the host reads.
  struct OTCpeHostIndex {
    // CA OT layers (Phase2OTRecHitsSoAConverter::beginRun): P modules of the OT barrel in detUnits order
    std::vector<int32_t> pOffset;  // index = GeomDet index - firstIndex; -1: not a P module of the OT barrel
    uint32_t nP = 0;
    uint16_t modulesInPixel = 0;
    // raw DetId -> table index of the valid entries, open addressing (linear probing, load <= 1/2): one cache line
    // per detset instead of TrackerGeometry::idToDetUnit's hash-map node plus the GeomDet read
    std::vector<uint64_t> idSlots;  // (detId << 32) | index; 0 = empty (DetId 0 is never an OT module)
    uint32_t idShift = 32;

    static constexpr uint32_t kFibonacciHash = 0x9e3779b1u;  // 2^32 / golden ratio
    static uint32_t slotOf(uint32_t id, uint32_t shift) { return (id * kFibonacciHash) >> shift; }
    void buildIdSlots(std::span<const OTCpeModule> modules) {
      uint32_t nValid = 0;
      for (auto const& entry : modules)
        nValid += entry.valid;
      uint32_t bits = 1;
      while ((1u << bits) < 2 * nValid)
        ++bits;
      idShift = 32 - bits;
      idSlots.assign(size_t(1) << bits, 0);
      const uint32_t mask = (1u << bits) - 1;
      for (uint32_t index = 0; index < modules.size(); ++index) {
        if (!modules[index].valid)
          continue;
        const uint32_t id = modules[index].detId;
        uint32_t slot = slotOf(id, idShift);
        while (idSlots[slot] != 0) {
          if (uint32_t(idSlots[slot] >> 32) == id)
            throw cms::Exception("MkFitAlpakaOTRecHits") << "DetId " << id << " twice in the OT CPE table";
          slot = (slot + 1) & mask;
        }
        idSlots[slot] = (uint64_t(id) << 32) | index;
      }
    }
    // table index of a valid entry with this DetId, or -1
    int32_t indexOf(uint32_t id) const {
      const uint32_t mask = idSlots.size() - 1;
      for (uint32_t slot = slotOf(id, idShift);; slot = (slot + 1) & mask) {
        const uint64_t entry = idSlots[slot];
        if (entry == 0)
          return -1;
        if (uint32_t(entry >> 32) == id)
          return int32_t(uint32_t(entry));
      }
    }
  };

  template <typename TDev>
  struct OTCpeTableESData {
    template <typename T>
    using Buf = alpaka::Buf<TDev, T, alpaka_common::Dim1D, alpaka_common::Idx>;
    Buf<OTCpeModule> modules;  // index = GeomDet index - firstIndex
    Buf<int32_t> pOffset;      // OTCpeHostIndex::pOffset for the device
    int32_t firstIndex;
    std::shared_ptr<const OTCpeHostIndex> hostIndex;

    OTCpeTableESData(Buf<OTCpeModule> modulesBuffer,
                     Buf<int32_t> pOffsetBuffer,
                     int32_t first,
                     std::shared_ptr<const OTCpeHostIndex> index)
        : modules(std::move(modulesBuffer)),
          pOffset(std::move(pOffsetBuffer)),
          firstIndex(first),
          hostIndex(std::move(index)) {}
    const OTCpeModule* data() const { return alpaka::getPtrNative(modules); }
  };

  using OTCpeTableESDataHost = OTCpeTableESData<alpaka_common::DevHost>;

}  // namespace mkfitdev

namespace cms::alpakatools {

  template <>
  struct CopyToDevice<mkfitdev::OTCpeTableESDataHost> {
    template <typename TQueue>
    static mkfitdev::OTCpeTableESData<alpaka::Dev<TQueue>> copyAsync(TQueue& queue,
                                                                     mkfitdev::OTCpeTableESDataHost const& src) {
      using TDev = alpaka::Dev<TQueue>;
      if constexpr (std::is_same_v<TDev, alpaka_common::DevHost>) {
        return src;
      } else {
        auto deviceModules = make_device_buffer<mkfitdev::OTCpeModule[]>(queue, alpaka::getExtentProduct(src.modules));
        alpaka::memcpy(queue, deviceModules, src.modules);
        auto devicePOffset = make_device_buffer<int32_t[]>(queue, alpaka::getExtentProduct(src.pOffset));
        alpaka::memcpy(queue, devicePOffset, src.pOffset);
        return mkfitdev::OTCpeTableESData<TDev>(
            std::move(deviceModules), std::move(devicePOffset), src.firstIndex, src.hostIndex);
      }
    }
  };

}  // namespace cms::alpakatools

#endif
