#ifndef RecoTracker_MkFitAlpaka_plugins_alpaka_MkFitAlpakaFitCpeTables_h
#define RecoTracker_MkFitAlpaka_plugins_alpaka_MkFitAlpakaFitCpeTables_h

// Host builder of the device PixelCPEGeneric tables of the mkFit final fit, per IOV: per CPE module (detParams order)
// the position constants, GenError template index and local B field as PixelCPEBase, and the flattened GenError stores.

#include <algorithm>
#include <unordered_map>
#include <vector>

#include "CondFormats/SiPixelObjects/interface/SiPixelGenErrorDBObject.h"
#include "CondFormats/SiPixelTransient/interface/SiPixelGenError.h"
#include "DataFormats/GeometryVector/interface/LocalVector.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "Geometry/CommonTopologies/interface/GeomDet.h"
#include "Geometry/CommonTopologies/interface/PixelTopology.h"
#include "Geometry/CommonTopologies/interface/SimplePixelTopology.h"
#include "Geometry/CommonTopologies/interface/SurfaceDeformation.h"
#include "Geometry/TrackerGeometryBuilder/interface/TrackerGeometry.h"
#include "MagneticField/Engine/interface/MagneticField.h"
#include "RecoLocalTracker/SiPixelRecHits/interface/PixelCPEFastParamsHost.h"
#include "RecoTracker/MkFitAlpaka/interface/fit/CpeESData.h"
#include "RecoTracker/MkFitAlpaka/interface/fit/CpeGeneric.h"

namespace mkfitdev::cpe {

  inline void flattenGenError(SiPixelGenErrorStore const& store, CpeTablesHost& tables) {
    auto const& head = store.head;
    if (head.Dtype < 0 || head.Dtype > 5 || head.NTy < 2 || head.NTyx < 1 || head.NTxx < 2)
      throw cms::Exception("MkFitAlpakaFitCpe")
          << "GenError ID " << head.ID << " not supported (Dtype " << head.Dtype << ", NTy/NTyx/NTxx " << head.NTy
          << "/" << head.NTyx << "/" << head.NTxx << ")";
    GenErrTemplate flat{};
    flat.id = head.ID;
    flat.NTy = head.NTy;
    flat.NTyx = head.NTyx;
    flat.NTxx = head.NTxx;
    flat.Dtype = head.Dtype;
    flat.qscale = head.qscale;
    flat.fbin0 = head.fbin[0];
    flat.fbin1 = head.fbin[1];
    flat.fbin2 = head.fbin[2];
    flat.cotalpha0 = store.enty[0].cotalpha;
    auto& pool = tables.pool;
    flat.offCotbY = pool.size();
    pool.insert(pool.end(), store.cotbetaY, store.cotbetaY + head.NTy);
    flat.offCotbX = pool.size();
    pool.insert(pool.end(), store.cotbetaX, store.cotbetaX + head.NTyx);
    flat.offCotaX = pool.size();
    pool.insert(pool.end(), store.cotalphaX, store.cotalphaX + head.NTxx);
    flat.offEnty = pool.size();
    for (int i = 0; i < head.NTy; ++i) {
      auto const& entry = store.enty[i];
      const float values[kEntY] = {
          entry.qavg, entry.syone, entry.yrmsgen[0], entry.yrmsgen[1], entry.yrmsgen[2], entry.yrmsgen[3]};
      pool.insert(pool.end(), values, values + kEntY);
    }
    flat.offEntx = pool.size();
    for (int iy = 0; iy < head.NTyx; ++iy)
      for (int ix = 0; ix < head.NTxx; ++ix)
        pool.insert(pool.end(), store.entx[iy][ix].xrmsgen, store.entx[iy][ix].xrmsgen + 4);
    flat.offSx = pool.size();
    for (int ix = 0; ix < head.NTxx; ++ix)
      pool.push_back(store.entx[0][ix].sxone);
    tables.templ.push_back(flat);
  }

  inline void buildCpeTables(PixelCPEFastParamsHost<pixelTopology::Phase2> const& params,
                             SiPixelGenErrorDBObject const& genErrDB,
                             TrackerGeometry const& geom,
                             MagneticField const& mf,
                             CpeTablesHost& tables) {
    tables = CpeTablesHost();
    std::vector<SiPixelGenErrorStore> store;
    if (!SiPixelGenError::pushfile(genErrDB, store))
      throw cms::Exception("MkFitAlpakaFitCpe") << "SiPixelGenError::pushfile failed";
    std::unordered_map<int, int> idToTempl;
    for (auto const& genError : store) {
      idToTempl.emplace(genError.head.ID, tables.templ.size());  // the first of equal IDs, as SiPixelGenError
      flattenGenError(genError, tables);
    }
    auto const& fastParams = *params.buffer().data();
    // the CPE modules are the det units of the inner tracker, which come first (PixelCPEBase::fillDetParams)
    auto const& detUnits = geom.detUnits();
    const int nMod = std::ranges::find_if(detUnits, [](GeomDet const* det) { return det->type().isOuterTracker(); }) -
                     detUnits.begin();
    if (nMod > int(pixelTopology::Phase2::numberOfModules))
      throw cms::Exception("MkFitAlpakaFitCpe")
          << nMod << " pixel modules in the geometry, more than the " << pixelTopology::Phase2::numberOfModules
          << " of the PixelCPEFastParams";
    tables.modules.resize(nMod);
    for (int i = 0; i < nMod; ++i) {
      auto const& dp = fastParams.detParams(i);
      GeomDet const& det = *detUnits[i];
      if (det.geographicalId().rawId() != dp.rawId)
        throw cms::Exception("MkFitAlpakaFitCpe")
            << "module " << i << " is " << det.geographicalId().rawId() << " in the geometry and " << dp.rawId
            << " in the PixelCPEFastParams";
      ModuleCpe& moduleCpe = tables.modules[i];
      moduleCpe.pitchX = dp.thePitchX;
      moduleCpe.pitchY = dp.thePitchY;
      moduleCpe.thickness =
          dp.isBarrel ? fastParams.commonParams().theThicknessB : fastParams.commonParams().theThicknessE;
      moduleCpe.shiftX = dp.shiftX;
      moduleCpe.shiftY = dp.shiftY;
      moduleCpe.chargeWidthX = dp.chargeWidthX;
      moduleCpe.chargeWidthY = dp.chargeWidthY;
      moduleCpe.nRows = dp.nRows;
      moduleCpe.nCols = dp.nCols;
      tables.rawToModule[dp.rawId] = i;
      // the host CPE throws when a hit needs a missing GenError template (SiPixelGenError::qbin): refuse it here
      const int genErrorID = genErrDB.getGenErrorID(dp.rawId);
      auto it = idToTempl.find(genErrorID);
      if (it == idToTempl.end())
        throw cms::Exception("MkFitAlpakaFitCpe")
            << "module " << dp.rawId << ": GenError ID " << genErrorID << " is not in the GenError payload";
      moduleCpe.templ = it->second;
      const LocalVector localField = det.surface().toLocal(mf.inTesla(det.surface().position()));
      moduleCpe.bz = localField.z();
      moduleCpe.bx = localField.x();
      // the position (localPositionTrackAngles) is linear in the pixel number: no big pixels, no surface deformation
      auto const& topo = dynamic_cast<PixelTopology const&>(det.topology());
      if (topo.bigpixelsX() || topo.bigpixelsY())
        throw cms::Exception("MkFitAlpakaFitCpe")
            << "module " << dp.rawId << " has big pixels, which the device CPE does not support";
      if (auto const* deformation = det.surfaceDeformation();
          deformation &&
          std::ranges::any_of(deformation->parameters(), [](double parameter) { return parameter != 0.; }))
        throw cms::Exception("MkFitAlpakaFitCpe")
            << "module " << dp.rawId << " has a surface deformation, which the device CPE does not support";
    }
  }

}  // namespace mkfitdev::cpe

#endif
