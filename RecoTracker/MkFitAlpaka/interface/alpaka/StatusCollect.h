#ifndef RecoTracker_MkFitAlpaka_interface_alpaka_StatusCollect_h
#define RecoTracker_MkFitAlpaka_interface_alpaka_StatusCollect_h

// Device-side filling of the per-event status product (src/alpaka/Status.dev.cc): zeroStatus, then collectStatus adds
// every StatusSources counter, asynchronous in the event queue; kernels may also atomicAdd on the counters directly.

#include <cstddef>
#include <cstdint>

#include "FWCore/Utilities/interface/Exception.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/StatusProduct.h"
#include "RecoTracker/MkFitAlpaka/interface/StatusProduct.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev {

  // A device scalar counter (int32 or uint32) and the status slot it is added to.
  struct StatusSource {
    const uint32_t* u32 = nullptr;
    const int32_t* i32 = nullptr;
    int index = 0;
  };

  struct StatusSources {
    static constexpr int kMax = ::mkfitdev::kMaxStatusCounters;
    StatusSource sources[kMax];
    int nSources = 0;
    // throws when full or for an index outside the status counters
    void add(const uint32_t* counter, int index) { push(StatusSource{counter, nullptr, index}); }
    void add(const int32_t* counter, int index) { push(StatusSource{nullptr, counter, index}); }
    // a counter member of a device struct, given its offsetof: the device pointer is not dereferenced on the host
    template <typename TCounter, typename TStruct>
    void addMember(const TStruct* object, std::size_t offset, int index) {
      add(reinterpret_cast<const TCounter*>(reinterpret_cast<const char*>(object) + offset), index);
    }

  private:
    void push(StatusSource const& source) {
      if (nSources >= kMax || source.index < 0 || source.index >= ::mkfitdev::kMaxStatusCounters)
        throw cms::Exception("LogicError") << "StatusSources: no room for status counter " << source.index;
      sources[nSources++] = source;
    }
  };

  void zeroStatus(Queue& queue, MkFitStatusDeviceObject& status);
  void collectStatus(Queue& queue, MkFitStatusDeviceObject& status, StatusSources const& sources);
  // single-slot increment from the host side of the module (e.g. the event-skipped flag)
  void addStatus(Queue& queue, MkFitStatusDeviceObject& status, int index, uint32_t value);

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev

#endif
