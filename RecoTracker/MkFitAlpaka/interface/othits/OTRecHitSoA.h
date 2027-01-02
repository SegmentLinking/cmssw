#ifndef RecoTracker_MkFitAlpaka_interface_othits_OTRecHitSoA_h
#define RecoTracker_MkFitAlpaka_interface_othits_OTRecHitSoA_h

// OT rechits made on the device as Phase2StripCPE makes the host rechits. Row = OT cluster key = the index of the legacy
// Phase2TrackerRecHits output (one rechit per cluster, same order).
#include <cstdint>

#include "DataFormats/Portable/interface/PortableHostCollection.h"
#include "DataFormats/SoATemplate/interface/SoALayout.h"
#include "RecoLocalTracker/Phase2TrackerRecHits/interface/Phase2StripCPEPosition.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/DeviceHitInput.h"

namespace mkfitdev {

  GENERATE_SOA_LAYOUT(OTRecHitSoALayout,
                      SOA_SCALAR(uint32_t, nHits),      // rows in use (= OT clusters of the event)
                      SOA_COLUMN(int32_t, module),      // GeomDet index (TrackerGeometry::detUnits() index)
                      SOA_COLUMN(uint32_t, detId),      // raw DetId
                      SOA_COLUMN(uint16_t, clustSize),  // Phase2TrackerCluster1D::size()
                      SOA_COLUMN(uint32_t, strip),      // firstStrip() | column() << 16 (kernel input)
                      SOA_COLUMN(float, lx),            // localPosition (Phase2StripCPE::localParameters)
                      SOA_COLUMN(float, ly),
                      SOA_COLUMN(float, exx),  // localPositionError xx, yy (xy = 0)
                      SOA_COLUMN(float, eyy),
                      SOA_COLUMN(float, gx),  // Surface::toGlobal(localPosition), with the contraction of
                      SOA_COLUMN(float, gy),  // the host build (first product fused)
                      SOA_COLUMN(float, gz))
  using OTRecHitSoA = OTRecHitSoALayout<>;
  using OTRecHitHostCollection = PortableHostCollection<OTRecHitSoA>;

  // strip column word: first strip in the low bits, column above
  constexpr uint32_t kOTFirstStripMask = 0xffffu, kOTColumnShift = 16;

  // Per OT GeomDet (index - firstIndex): the surface, the parameters of phase2StripCPE::localPosition and the local errors
  // of its Phase2StripCPE, built per IOV on the host.
  struct OTCpeModule {
    HitModuleDev surface;
    phase2StripCPE::ModuleParams position;
    float exx, eyy;
    uint32_t detId;
    int32_t valid;  // 1: OT GeomDetUnit with a RectangularPixelPhase2Topology
  };

}  // namespace mkfitdev

#endif
