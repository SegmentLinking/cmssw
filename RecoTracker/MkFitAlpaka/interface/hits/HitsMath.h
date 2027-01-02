#ifndef RecoTracker_MkFitAlpaka_interface_hits_HitsMath_h
#define RecoTracker_MkFitAlpaka_interface_hits_HitsMath_h

#include <cmath>
#include <cstdint>

#include <alpaka/alpaka.hpp>

namespace mkfitdev::hitsmath {

  // axis_base::from_R_to_?_bin: std::floor(...) to unsigned short through a 32-bit int (gcc/x86 cvttss2si), low 16
  // bits kept. A value without an int32_t (infinite, NaN or too large) gives bin 0, checked before the conversion: the
  // conversion itself is undefined for it. The callers clamp such values of a bounded axis as MkFitCore does.
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE uint16_t toBin(float value) {
    constexpr float kIntRange = 2147483648.f;
    const float bin = floorf(value);
    const int32_t converted = bin >= -kIntRange && bin < kIntRange ? static_cast<int32_t>(bin) : 0;
    return static_cast<uint16_t>(static_cast<uint32_t>(converted));
  }

}  // namespace mkfitdev::hitsmath

#endif
