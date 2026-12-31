#ifndef RecoTracker_MkFitAlpaka_interface_hits_DeviceHitRawSoA_h
#define RecoTracker_MkFitAlpaka_interface_hits_DeviceHitRawSoA_h

// Device hit input (module-internal scratch): per pixel HitSoA row (legacy cluster key), the pixel rechit SoA row
// (kNoHit: no hit) and the legacy cluster sizes. The legacy pixel row order only: with pixelRowsFromSoA the pixel rows
// are the pixel rechit SoA rows and need no host rows.
#include <cstdint>

#include "DataFormats/Portable/interface/PortableHostCollection.h"
#include "DataFormats/SoATemplate/interface/SoALayout.h"

namespace mkfitdev {
  GENERATE_SOA_LAYOUT(DeviceHitRawSoALayout, SOA_COLUMN(uint32_t, srcRow), SOA_COLUMN(uint32_t, spans))
  using DeviceHitRawSoA = DeviceHitRawSoALayout<>;
  using DeviceHitRawHostCollection = PortableHostCollection<DeviceHitRawSoA>;
  constexpr uint32_t kNoHit = 0xffffffffu;
  // pixel spans word: sizeX in the low bits, sizeY above
  constexpr uint32_t kSpanXMask = 0xffffu, kSpanYShift = 16;
}  // namespace mkfitdev

#endif
