#ifndef RecoTracker_MkFitAlpaka_interface_StatusProduct_h
#define RecoTracker_MkFitAlpaka_interface_StatusProduct_h

// Per-event status of the device chain: every overflow, truncation and skip counter; non-zero = the output differs from
// MkFitCore for a known reason. New counter: an enum entry before kNumStatusCounters + its name in statusCounterName.

#include <cstdint>

#include "DataFormats/Portable/interface/PortableHostObject.h"

namespace mkfitdev {

  enum StatusCounter : int {
    kEventSkipped = 0,     // EventOfHits beyond the device build limits: mkFit skipped for the event
    kEohOverflowFirst,     // EventOfHits: nOverflowFirst (bin first-hit index >= 2^18)
    kEohOverflowCount,     // EventOfHits: nOverflowCount (bin hit count >= 2^14)
    kSeedHitsTruncated,    // seeds with more than kMaxSeedHits hits (SeedSoA nOverflowHits): extra hits lost
    kHotOverflowSeeds,     // seeds failed by a HoT pool overflow (SeedCandsSoA nOverflowHots)
    kTrackOverflow,        // tracks dropped because the TrackSoA was full (TrackSoA nOverflowTracks)
    kTrackHitsOverflow,    // tracks whose hit list exceeded kMaxTrkHits (TrackSoA nOverflowHits)
    kFitOverflow,          // final fit: more than kMaxTrkHits hits to order (FitCounters nOverflow)
    kFitHitCountMismatch,  // final fit: nFoundHits != hits with index >= 0 (FitCounters nHitCountMismatch)
    kRepackErrors,         // backward-search repack applied a number of times other than once
    kCpeClusterOverflow,   // device fit CPE clusters: digis whose SoA cluster index is out of range
    kCpeClusterRefErrors,  // device fit CPE clusters: mkFit pixel rows whose (module, originalId) names no SoA cluster
    kNumStatusCounters
  };

  constexpr int kMaxStatusCounters = 32;
  static_assert(kNumStatusCounters <= kMaxStatusCounters, "MkFitStatus: raise kMaxStatusCounters");

  inline constexpr const char* statusCounterName(int i) {
    switch (i) {
      case kEventSkipped:
        return "eventSkipped";
      case kEohOverflowFirst:
        return "eohOverflowFirst";
      case kEohOverflowCount:
        return "eohOverflowCount";
      case kSeedHitsTruncated:
        return "seedHitsTruncated";
      case kHotOverflowSeeds:
        return "hotOverflowSeeds";
      case kTrackOverflow:
        return "trackOverflow";
      case kTrackHitsOverflow:
        return "trackHitsOverflow";
      case kFitOverflow:
        return "fitOverflow";
      case kFitHitCountMismatch:
        return "fitHitCountMismatch";
      case kRepackErrors:
        return "repackErrors";
      case kCpeClusterOverflow:
        return "cpeClusterOverflow";
      case kCpeClusterRefErrors:
        return "cpeClusterRefErrors";
      default:
        return "unused";
    }
  }

  struct MkFitStatus {
    uint32_t counter[kMaxStatusCounters];
  };

  using MkFitStatusHostObject = PortableHostObject<MkFitStatus>;

}  // namespace mkfitdev

#endif
