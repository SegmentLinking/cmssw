#ifndef RecoTracker_MkFitAlpaka_interface_es_ESLayouts_h
#define RecoTracker_MkFitAlpaka_interface_es_ESLayouts_h

// SoA layouts of the device-resident mkFit geometry (mkfit::TrackerInfo / LayerInfo / ModuleInfo / material map).

#include <cstdint>

#include "DataFormats/SoATemplate/interface/SoALayout.h"

namespace mkfitdev {

  // One row per mkFit layer, row index = layer id.
  GENERATE_SOA_LAYOUT(LayerInfoLayout,
                      // LayerInfo members
                      SOA_COLUMN(int, layer_type),  // mkfitdev::LayerType / LayerInfo::LayerType_e
                      SOA_COLUMN(float, rin),
                      SOA_COLUMN(float, rout),
                      SOA_COLUMN(float, zmin),
                      SOA_COLUMN(float, zmax),
                      SOA_COLUMN(float, propagate_to),
                      SOA_COLUMN(float, q_bin),
                      SOA_COLUMN(float, hole_r_min),
                      SOA_COLUMN(float, hole_r_max),
                      SOA_COLUMN(bool, has_r_range_hole),
                      SOA_COLUMN(bool, is_pixel),
                      SOA_COLUMN(bool, has_charge),
                      // the other sensor layer of a module pair, -1 if none (TrackerInfo::setup_double_layers)
                      SOA_COLUMN(int, double_layer_partner),
                      // global module row = module_begin + short id (LayerInfo::short_id)
                      SOA_COLUMN(int, module_begin),
                      // q binning of LayerOfHits, as LayerOfHits::Initializator(const LayerInfo&) computes it
                      SOA_COLUMN(float, q_min),
                      SOA_COLUMN(float, q_max),
                      SOA_COLUMN(uint32_t, n_q))

  // One row per module, ordered by (layer, short id).
  GENERATE_SOA_LAYOUT(ModuleInfoLayout,
                      SOA_COLUMN(float, pos_x),
                      SOA_COLUMN(float, pos_y),
                      SOA_COLUMN(float, pos_z),
                      SOA_COLUMN(float, zdir_x),  // normal to the module plane
                      SOA_COLUMN(float, zdir_y),
                      SOA_COLUMN(float, zdir_z),
                      SOA_COLUMN(float, xdir_x),  // precise / "phi" direction
                      SOA_COLUMN(float, xdir_y),
                      SOA_COLUMN(float, xdir_z),
                      // the module's own material (ModuleInfo::radl / bbxi from MediumProperties
                      // radLen and xi), read by the final fit with FinalFitFlags::material_per_module
                      SOA_COLUMN(float, radl),
                      SOA_COLUMN(float, bbxi))

  // (z, r) material map of TrackerInfo: row = binZ * nbins_r + binR (rectvec order); bins and factors in ESSizes.
  GENERATE_SOA_LAYOUT(MaterialLayout, SOA_COLUMN(float, bbxi), SOA_COLUMN(float, radl))

  using LayerInfoSoA = LayerInfoLayout<>;
  using ModuleInfoSoA = ModuleInfoLayout<>;
  using MaterialSoA = MaterialLayout<>;

}  // namespace mkfitdev

#endif
