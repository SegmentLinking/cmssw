// ESProducer of the per-module table of the device OT rechits, once per IOV of TkPhase2OTCPERecord (host product + one
// device copy per device), read by MkFitAlpakaOTRecHitsProducer through its 'cpeTable' parameter.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>

#include "DataFormats/DetId/interface/DetId.h"
#include "DataFormats/GeometryVector/interface/LocalVector.h"
#include "DataFormats/Phase2TrackerCluster/interface/Phase2TrackerCluster1D.h"
#include "DataFormats/SiPixelDetId/interface/PixelSubdetector.h"
#include "DataFormats/SiStripDetId/interface/StripSubdetector.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/ESGetToken.h"
#include "FWCore/Utilities/interface/ESInputTag.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "Geometry/CommonTopologies/interface/GeomDetEnumerators.h"
#include "Geometry/CommonTopologies/interface/PixelGeomDetUnit.h"
#include "Geometry/CommonTopologies/interface/ProxyPixelTopology.h"
#include "Geometry/Records/interface/TrackerDigiGeometryRecord.h"
#include "Geometry/TrackerGeometryBuilder/interface/RectangularPixelPhase2Topology.h"
#include "Geometry/TrackerGeometryBuilder/interface/TrackerGeometry.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/ESProducer.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/ModuleFactory.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "RecoLocalTracker/ClusterParameterEstimator/interface/ClusterParameterEstimator.h"
#include "RecoLocalTracker/Phase2TrackerRecHits/interface/Phase2StripCPE.h"
#include "RecoLocalTracker/Records/interface/TkPhase2OTCPERecord.h"

#include "RecoTracker/MkFitAlpaka/interface/othits/OTCpeTableESData.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  class MkFitAlpakaOTCpeTableESProducer : public ESProducer {
  public:
    MkFitAlpakaOTCpeTableESProducer(edm::ParameterSet const& iConfig) : ESProducer(iConfig) {
      auto cc = setWhatProduced(this, iConfig.getParameter<std::string>("ComponentName"));
      geomToken_ = cc.consumes();
      cpeToken_ = cc.consumes(iConfig.getParameter<edm::ESInputTag>("Phase2StripCPE"));
    }

    static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
      edm::ParameterSetDescription desc;
      desc.add<std::string>("ComponentName", "MkFitAlpakaOTCpeTable");
      desc.add<edm::ESInputTag>("Phase2StripCPE", edm::ESInputTag("phase2StripCPEESProducer", "Phase2StripCPE"))
          ->setComment("the Phase2StripCPE (as hltSiPhase2RecHits); its per-module numbers fill the table");
      descriptions.addWithDefaultLabel(desc);
    }

    std::unique_ptr<::mkfitdev::OTCpeTableESDataHost> produce(TkPhase2OTCPERecord const& iRecord) {
      auto const& geom = iRecord.get(geomToken_);
      auto const* cpe = dynamic_cast<Phase2StripCPE const*>(&iRecord.get(cpeToken_));
      if (cpe == nullptr)
        throw cms::Exception("MkFitAlpakaOTRecHits") << "the configured OT CPE is not a Phase2StripCPE";
      // first OT GeomDetUnit index, as Phase2StripCPE::fillParam
      auto const& dus = geom.detUnits();
      uint32_t firstIndex = dus.size();
      for (unsigned int i = 3; i < 7; ++i) {
        const auto offset = geom.offsetDU(GeomDetEnumerators::tkDetEnum[i]);
        if (offset != dus.size() && offset < firstIndex)
          firstIndex = offset;
      }
      const uint32_t nModules = dus.size() - firstIndex;
      auto modules = cms::alpakatools::make_host_buffer<::mkfitdev::OTCpeModule[]>(std::max(nModules, 1u));
      for (auto i = firstIndex; i != dus.size(); ++i) {
        auto& cpeModule = modules[i - firstIndex];
        std::memset(&cpeModule, 0, sizeof(cpeModule));
        auto const* det = dynamic_cast<PixelGeomDetUnit const*>(dus[i]);
        if (det == nullptr || det->index() != int(i))
          continue;
        // PixelGeomDetUnit holds a ProxyPixelTopology (surface deformations); localX/localY forward to the wrapped one
        PixelTopology const* pixelTopology = &det->specificTopology();
        if (auto const* proxy = dynamic_cast<ProxyPixelTopology const*>(pixelTopology))
          pixelTopology = &proxy->specificTopology();
        auto const* topo = dynamic_cast<RectangularPixelPhase2Topology const*>(pixelTopology);
        if (topo == nullptr)
          continue;
        // Phase2StripCPE::fillParam, verbatim
        auto pitch_x = topo->pitch().first;
        auto thickness = det->specificSurface().bounds().thickness();
        auto drift = cpe->driftDirection(*det) * thickness;
        auto lvec = drift + LocalVector(0, 0, -thickness);
        float coveredStrips = lvec.x() / pitch_x;
        cpeModule.halfCovered = 0.5f * coveredStrips;
        // errors exactly as the CPE returns them
        const auto params = cpe->localParameters(Phase2TrackerCluster1D(0, 0, 1), *det);
        cpeModule.exx = params.second.xx();
        cpeModule.eyy = params.second.yy();
        if (params.second.xy() != 0.f)
          throw cms::Exception("MkFitAlpakaOTRecHits") << "Phase2StripCPE local error xy != 0 for det index " << i;
        // RectangularPixelPhase2Topology::localX/localY constants (same integer and float expressions)
        const int nrows = topo->nrows(), ncols = topo->ncolumns(), rpr = topo->rowsperroc(), cpr = topo->colsperroc();
        cpeModule.pitchX = topo->pitch().first;
        cpeModule.pitchY = topo->pitch().second;
        cpeModule.bigPitchX = topo->pitchbigpixelX();
        cpeModule.bigPitchY = topo->pitchbigpixelY();
        cpeModule.xOffset = topo->xoffset();
        cpeModule.yOffset = topo->yoffset();
        const int ispixSecondHalf = 1;  // the int factor of the second-half terms of localX/localY
        cpeModule.xHalfTerm = ispixSecondHalf * 2 * cpeModule.bigPitchX * nrows / rpr;
        cpeModule.yHalfTerm = ispixSecondHalf * cpeModule.bigPitchY * ncols / cpr;
        cpeModule.xA = nrows / 2 - 2;
        cpeModule.xShift = 2 * nrows / rpr;
        cpeModule.xB = nrows / 2 - 2 + 2 * nrows / rpr;
        cpeModule.yA = ncols / 2 - 1;
        cpeModule.yShift = ncols / cpr;
        cpeModule.yB = ncols / 2 - 1 + ncols / cpr;
        // Surface rotation rows and position (GloballyPositioned<float>)
        auto const& surface = det->surface();
        auto const& rot = surface.rotation();
        const float rows[9] = {
            rot.xx(), rot.xy(), rot.xz(), rot.yx(), rot.yy(), rot.yz(), rot.zx(), rot.zy(), rot.zz()};
        for (int j = 0; j < 9; ++j)
          cpeModule.rotation[j] = rows[j];
        cpeModule.position[0] = surface.position().x();
        cpeModule.position[1] = surface.position().y();
        cpeModule.position[2] = surface.position().z();
        cpeModule.detId = det->geographicalId().rawId();
        cpeModule.valid = 1;
      }
      auto hostIndex = std::make_shared<::mkfitdev::OTCpeHostIndex>();
      // CA OT layers: P modules of the OT barrel in detUnits order (Phase2OTRecHitsSoAConverter::beginRun)
      hostIndex->pOffset.assign(nModules, -1);
      uint32_t nPixelModules = 0, nP = 0;
      for (auto const* detUnit : dus) {
        const DetId detId = detUnit->geographicalId();
        if (detId.subdetId() == PixelSubdetector::PixelBarrel || detId.subdetId() == PixelSubdetector::PixelEndcap)
          ++nPixelModules;
        if (geom.getDetectorType(detId) == TrackerGeometry::ModuleType::Ph2PSP &&
            detId.subdetId() == StripSubdetector::TOB) {
          const int32_t tableIndex = detUnit->index() - int32_t(firstIndex);
          if (tableIndex < 0 || tableIndex >= int32_t(nModules))
            throw cms::Exception("MkFitAlpakaOTRecHits") << "P module outside the OT index range";
          hostIndex->pOffset[tableIndex] = int32_t(nP++);
        }
      }
      hostIndex->nP = nP;
      hostIndex->modulesInPixel = uint16_t(nPixelModules);
      auto pOffset = cms::alpakatools::make_host_buffer<int32_t[]>(std::max(nModules, 1u));
      std::copy(hostIndex->pOffset.begin(), hostIndex->pOffset.end(), pOffset.data());
      hostIndex->buildIdSlots({modules.data(), nModules});
      return std::make_unique<::mkfitdev::OTCpeTableESDataHost>(
          std::move(modules), std::move(pOffset), int32_t(firstIndex), std::move(hostIndex));
    }

  private:
    edm::ESGetToken<TrackerGeometry, TrackerDigiGeometryRecord> geomToken_;
    edm::ESGetToken<ClusterParameterEstimator<Phase2TrackerCluster1D>, TkPhase2OTCPERecord> cpeToken_;
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

DEFINE_FWK_EVENTSETUP_ALPAKA_MODULE(MkFitAlpakaOTCpeTableESProducer);
