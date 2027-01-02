#ifndef RecoTracker_MkFitAlpaka_interface_StatusReport_h
#define RecoTracker_MkFitAlpaka_interface_StatusReport_h

// Host helpers for the per-event status product: warnIfNotClean (production, LogWarning listing the non-zero counters)
// and assertClean (test / menu checks, throws cms::Exception("MkFitAlpakaStatus")).

#include <sstream>
#include <string>

#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "RecoTracker/MkFitAlpaka/interface/StatusProduct.h"

namespace mkfitdev {

  inline bool isClean(MkFitStatus const& status) {
    for (int i = 0; i < kMaxStatusCounters; ++i)
      if (status.counter[i] != 0 && !isMkFitCoreLoss(i))
        return false;
    return true;
  }

  // "name=value name=value" of the non-zero counters
  inline std::string describeStatus(MkFitStatus const& status) {
    std::ostringstream out;
    for (int i = 0; i < kMaxStatusCounters; ++i)
      if (status.counter[i] != 0)
        out << (out.tellp() > 0 ? " " : "") << statusCounterName(i) << "[" << i << "]=" << status.counter[i];
    return out.str();
  }

  // returns true if clean
  inline bool warnIfNotClean(MkFitStatus const& status, std::string const& label) {
    if (isClean(status))
      return true;
    edm::LogWarning("MkFitAlpakaStatus") << label << ": device chain status not clean (output differs from the "
                                         << "reference for a known reason): " << describeStatus(status);
    return false;
  }

  inline void assertClean(MkFitStatus const& status, std::string const& label) {
    if (!isClean(status))
      throw cms::Exception("MkFitAlpakaStatus")
          << label << ": device chain status not clean: " << describeStatus(status);
  }

}  // namespace mkfitdev

#endif
