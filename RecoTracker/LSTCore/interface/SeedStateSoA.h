#ifndef RecoTracker_LSTCore_interface_SeedStateSoA_h
#define RecoTracker_LSTCore_interface_SeedStateSoA_h

#include <cstdint>

#include <alpaka/alpaka.hpp>

#include "RecoTracker/LSTCore/interface/Common.h"

namespace lst {

  // The encoding of the hit a fitted state sits on (lst::FittedState::stateHit): bit 31 clear = an OT hit, the rest
  // is its LSTOTHits index; bit 31 set = position k in the state's pixel track, the rest is k.
  // A state with no hit to sit on has lst::kInvalidU32Idx, which has bit 31 set: check it before decoding.
  constexpr uint32_t kStateHitPixelBit = 0x80000000u;

  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE constexpr uint32_t encodeStateHitOT(uint32_t otHitIndex) { return otHitIndex; }

  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE constexpr uint32_t encodeStateHitPixel(uint32_t positionInTrack) {
    return kStateHitPixelBit | positionInTrack;
  }

  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE constexpr bool stateHitIsPixel(uint32_t stateHit) {
    return (stateHit & kStateHitPixelBit) != 0;
  }

  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE constexpr uint32_t stateHitIndex(uint32_t stateHit) {
    return stateHit & ~kStateHitPixelBit;
  }

  enum class StateHitKind : uint8_t {
    kInvalid,     // lst::kInvalidU32Idx: the state has no hit to sit on
    kOT,          // index is the LSTOTHits index
    kPixel,       // index is the position in the state's pixel track
    kOutOfRange,  // an OT index not below nOTHits, or a pixel-track position not below nPixelTrackHits
  };

  struct DecodedStateHit {
    StateHitKind kind;
    uint32_t index;  // the decoded index; meaningful for kOT and kPixel only
  };

  // nOTHits: the number of LSTOTHits hits; nPixelTrackHits: the hit count of the state's pixel track, 0 if it has none.
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE constexpr DecodedStateHit decodeStateHit(uint32_t stateHit,
                                                                               uint32_t nOTHits,
                                                                               uint32_t nPixelTrackHits) {
    // tested first: the sentinel has the pixel bit set
    if (stateHit == kInvalidU32Idx)
      return {StateHitKind::kInvalid, stateHit};
    const uint32_t index = stateHitIndex(stateHit);
    const bool inRange = stateHitIsPixel(stateHit) ? index < nPixelTrackHits : index < nOTHits;
    if (!inRange)
      return {StateHitKind::kOutOfRange, index};
    return {stateHitIsPixel(stateHit) ? StateHitKind::kPixel : StateHitKind::kOT, index};
  }

}  // namespace lst

#endif
