#ifndef RecoTracker_MkFitAlpaka_interface_es_ESData_h
#define RecoTracker_MkFitAlpaka_interface_es_ESData_h

// ES product of MkFitAlpaka: device-resident mkFit geometry, material and iteration configuration (LSTESData style),
// made on the host by MkFitAlpakaESProducer and copied to each device with CopyToDevice below.

#include <memory>
#include <type_traits>
#include <utility>

#include <alpaka/alpaka.hpp>

#include "DataFormats/Portable/interface/PortableCollection.h"
#include "DataFormats/Portable/interface/PortableHostCollection.h"
#include "DataFormats/Portable/interface/PortableHostObject.h"
#include "DataFormats/Portable/interface/PortableObject.h"
#include "HeterogeneousCore/AlpakaInterface/interface/CopyToDevice.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/CandEngineTypes.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESConfig.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESLayouts.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESView.h"
#include "RecoTracker/MkFitAlpaka/interface/es/MaterialView.h"
#include "RecoTracker/MkFitAlpaka/interface/math/Config.h"
#include "RecoTracker/MkFitAlpaka/interface/v2p2/V2p2Plan.h"

namespace mkfit {
  class TrackerInfo;
  class IterationConfig;
}  // namespace mkfit

namespace mkfitdev {

  // Sizes and material-map scalars, kept on the host for every memory space (kernel launch sizing, MaterialView).
  struct ESSizes {
    int nLayers = 0;
    int nModules = 0;
    int matNBinsZ = 0;
    int matNBinsR = 0;
    float matFacZ = 0.f;
    float matFacR = 0.f;
    Config::BFieldParams bField;  // mkfit::Config::mag_* at fill time (from the ES): track building
    // mkfit::Config::mag_fit_* at fill time (from the ES): the final fit
    Config::BFieldParams bFieldFit{Config::mag_fit_c1, Config::mag_fit_b0, Config::mag_fit_b1, Config::mag_fit_a};
  };

  template <typename TDev>
  struct ESData {
    // Using shared_ptr so that for the serial backend all streams can use the same data (as LSTESData)
    std::shared_ptr<const PortableCollection<TDev, LayerInfoSoA>> layers;
    std::shared_ptr<const PortableCollection<TDev, ModuleInfoSoA>> modules;
    std::shared_ptr<const PortableCollection<TDev, MaterialSoA>> material;
    std::shared_ptr<const PortableObject<TDev, ESConfig>> config;
    // tables of the track building: layers and module planes as its kernels read them, and the layer plans of the
    // forward and backward searches
    std::shared_ptr<const PortableCollection<TDev, EngineLayerSoA>> engineLayers;
    std::shared_ptr<const PortableCollection<TDev, EngineModuleSoA>> engineModules;
    std::shared_ptr<const PortableCollection<TDev, V2p2StepSoA>> fwdSteps;
    std::shared_ptr<const PortableCollection<TDev, V2p2StepSoA>> bkwSteps;
    // host copy of the configuration, shared between the ESData<TDev> of all devices (host-side steering)
    std::shared_ptr<const PortableHostObject<ESConfig>> hostConfig;
    ESSizes sizes;

    ESData(std::shared_ptr<const PortableCollection<TDev, LayerInfoSoA>> layersIn,
           std::shared_ptr<const PortableCollection<TDev, ModuleInfoSoA>> modulesIn,
           std::shared_ptr<const PortableCollection<TDev, MaterialSoA>> materialIn,
           std::shared_ptr<const PortableObject<TDev, ESConfig>> configIn,
           std::shared_ptr<const PortableCollection<TDev, EngineLayerSoA>> engineLayersIn,
           std::shared_ptr<const PortableCollection<TDev, EngineModuleSoA>> engineModulesIn,
           std::shared_ptr<const PortableCollection<TDev, V2p2StepSoA>> fwdStepsIn,
           std::shared_ptr<const PortableCollection<TDev, V2p2StepSoA>> bkwStepsIn,
           std::shared_ptr<const PortableHostObject<ESConfig>> hostConfigIn,
           ESSizes const& sizesIn)
        : layers(std::move(layersIn)),
          modules(std::move(modulesIn)),
          material(std::move(materialIn)),
          config(std::move(configIn)),
          engineLayers(std::move(engineLayersIn)),
          engineModules(std::move(engineModulesIn)),
          fwdSteps(std::move(fwdStepsIn)),
          bkwSteps(std::move(bkwStepsIn)),
          hostConfig(std::move(hostConfigIn)),
          sizes(sizesIn) {}

    // Views into this memory space; pass by value to kernels.
    ESView view() const {
      return ESView{layers->const_view(),
                    modules->const_view(),
                    MaterialView{material->const_view().metadata().addressOf_bbxi(),
                                 material->const_view().metadata().addressOf_radl(),
                                 sizes.matNBinsZ,
                                 sizes.matNBinsR,
                                 sizes.matFacZ,
                                 sizes.matFacR,
                                 sizes.bField,
                                 sizes.bFieldFit},
                    config->const_data()};
    }

    ESConfig const& hostConfigValue() const { return hostConfig->const_value(); }
  };

  using ESDataHost = ESData<alpaka_common::DevHost>;

  // Host product from its layers, modules, material and configuration; adds the tables of the track building.
  std::unique_ptr<ESDataHost> makeESDataHost(std::shared_ptr<const PortableHostCollection<LayerInfoSoA>> layers,
                                             std::shared_ptr<const PortableHostCollection<ModuleInfoSoA>> modules,
                                             std::shared_ptr<const PortableHostCollection<MaterialSoA>> material,
                                             std::shared_ptr<const PortableHostObject<ESConfig>> config,
                                             ESSizes const& sizes);

  // Fill the host product from the MkFitCore host ES objects and the runtime mkfit::Config values; throws
  // cms::Exception on anything beyond the fixed capacities, non-empty hit-window parameters and unknown function names.
  std::unique_ptr<ESDataHost> fillESDataHost(mkfit::TrackerInfo const& trackerInfo,
                                             mkfit::IterationConfig const& iterConfig);

}  // namespace mkfitdev

namespace cms::alpakatools {

  template <>
  struct CopyToDevice<mkfitdev::ESDataHost> {
    template <typename TQueue>
    static mkfitdev::ESData<alpaka::Dev<TQueue>> copyAsync(TQueue& queue, mkfitdev::ESDataHost const& src) {
      using TDev = alpaka::Dev<TQueue>;
      if constexpr (std::is_same_v<TDev, alpaka_common::DevHost>) {
        return src;
      } else {
        auto copyColl = [&queue](auto const& hostColl) {
          using Layout = typename std::remove_cvref_t<decltype(hostColl)>::Layout;
          return std::make_shared<const PortableCollection<TDev, Layout>>(
              CopyToDevice<PortableHostCollection<Layout>>::copyAsync(queue, hostColl));
        };
        return mkfitdev::ESData<TDev>(
            copyColl(*src.layers),
            copyColl(*src.modules),
            copyColl(*src.material),
            std::make_shared<const PortableObject<TDev, mkfitdev::ESConfig>>(
                CopyToDevice<PortableHostObject<mkfitdev::ESConfig>>::copyAsync(queue, *src.config)),
            copyColl(*src.engineLayers),
            copyColl(*src.engineModules),
            copyColl(*src.fwdSteps),
            copyColl(*src.bkwSteps),
            src.hostConfig,
            src.sizes);
      }
    }
  };

}  // namespace cms::alpakatools

#endif
