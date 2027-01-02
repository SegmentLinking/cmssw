#ifndef RecoTracker_MkFitAlpaka_plugins_alpaka_MkFitAlpakaEventOfHitsModuleTable_h
#define RecoTracker_MkFitAlpaka_plugins_alpaka_MkFitAlpakaEventOfHitsModuleTable_h

// Host builder of the device hit input's per-module table (rotation, position, mkFit layer, uniqueIdInLayer per
// GeomDet index), for MkFitAlpakaEventOfHitsModuleTableESProducer.

#include <algorithm>
#include <cstdint>
#include <vector>

#include "DataFormats/DetId/interface/DetId.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "Geometry/TrackerGeometryBuilder/interface/TrackerGeometry.h"
#include "RecoTracker/MkFit/interface/MkFitGeometry.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/DeviceHitInput.h"

namespace mkfitdev {

  inline std::vector<HitModuleDev> buildHitModuleTable(TrackerGeometry const& geom, MkFitGeometry const& mkFitGeom) {
    uint32_t nModules = 0;
    for (auto const* det : geom.detUnits())
      nModules = std::max<uint32_t>(nModules, det->index() + 1);
    std::vector<HitModuleDev> table(nModules, HitModuleDev{{0, 0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0}, -1, 0});
    for (auto const* det : geom.detUnits()) {
      const auto& surface = det->surface();
      const auto& rot = surface.rotation();
      const DetId detId = det->geographicalId();
      // as in the host converters, a module that mkFit does not know is an error
      const int layer = mkFitGeom.mkFitLayerNumber(detId);
      if (layer < 0)
        throw cms::Exception("MkFitAlpakaEventOfHits")
            << "tracker module " << detId.rawId() << " is not in an mkFit layer";
      table[det->index()] = {{rot.xx(), rot.xy(), rot.xz(), rot.yx(), rot.yy(), rot.yz(), rot.zx(), rot.zy(), rot.zz()},
                             {surface.position().x(), surface.position().y(), surface.position().z()},
                             layer,
                             mkFitGeom.uniqueIdInLayer(layer, detId.rawId())};
    }
    return table;
  }

}  // namespace mkfitdev

#endif
