#ifndef RecoTracker_MkFitAlpaka_src_alpaka_prop_PropagationFlags_h
#define RecoTracker_MkFitAlpaka_src_alpaka_prop_PropagationFlags_h

// Device mirror of mkfit::PropagationFlags (interface/PropagationConfig.h): the TrackerInfo back-pointer is replaced by
// the flat material map view, which also carries the field constants of both field models.

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "RecoTracker/MkFitAlpaka/interface/es/MaterialView.h"
#include "RecoTracker/MkFitAlpaka/interface/math/Config.h"

namespace mkfitdev::prop {

  // PF_none ... PF_use_fit_b_field: MkFitCore's names and bits (static_assert in src/esFill.cc), so the int constructor
  // reads a MkFitCore mask; the device-only bits above them select the steps of MkFitCore's final fit (FinalFit.cc).
  enum PropagationFlagsEnum {
    PF_none = 0,
    PF_use_param_b_field = 0x1,
    PF_apply_material = 0x2,
    PF_copy_input_state_on_fail = 0x4,
    PF_use_fit_b_field = 0x8,
    // test helpers from here on: production sets the matching members directly
    PF_b_field_at_mid = 0x10,
    PF_radial_field_corr = 0x20,
    PF_eloss_by_pass = 0x40,
    PF_eloss_outward = 0x80,
    PF_final_fit = 0x100
  };

  struct PropagationFlags {
    ::mkfitdev::MaterialView material{nullptr, nullptr, 0, 0, 0.f, 0.f, {}, {}};
    bool use_param_b_field = false;
    bool apply_material = false;
    // not read: MkFitCore's check of it is commented out, the input state is restored on a failure unconditionally
    bool copy_input_state_on_fail = false;
    // The parametrised field of the final fit (MaterialView::bFieldFit = Config::bFieldFromZRFit) at the start of
    // each step; without it, the building constants (MaterialView::bField).
    bool use_fit_b_field = false;

    // The remaining flags are the final fit's own choices (mkfit::FinalFitFlags, final_fit::Pass in FinalFit.cc), e.g.
    // B at each step's chord midpoint and, with use_fit_b_field, the radial-field half-kicks, as in MkFitCore.
    bool b_field_at_mid = false;
    bool radial_field_corr = false;
    // Energy-loss sign from the direction of the pass (eloss_outward: +1, the forward pass loses energy; else -1) in
    // place of each step's path length (eloss_sign_from_path).
    bool eloss_by_pass = false;
    bool eloss_outward = false;
    // The final fit's sequences: the path solve falls back to the straight line (else 0) where its first solve is not
    // finite (helix_step), and the Kalman update keeps the covariance in Joseph form (update_joseph).
    bool final_fit = false;
    // The per-lane |p| of the multiple-scattering noise (final_fit::Pass::ms_ref_p) is not a flag: the propagation
    // takes it as an explicit MPlexQF argument (msRefP).

    PropagationFlags() = default;
    // test helper
    ALPAKA_FN_HOST_ACC PropagationFlags(int pfe, const ::mkfitdev::MaterialView& mv)
        : material(mv),
          use_param_b_field(pfe & PF_use_param_b_field),
          apply_material(pfe & PF_apply_material),
          copy_input_state_on_fail(pfe & PF_copy_input_state_on_fail),
          use_fit_b_field(pfe & PF_use_fit_b_field),
          b_field_at_mid(pfe & PF_b_field_at_mid),
          radial_field_corr(pfe & PF_radial_field_corr),
          eloss_by_pass(pfe & PF_eloss_by_pass),
          eloss_outward(pfe & PF_eloss_outward),
          final_fit(pfe & PF_final_fit) {}

    // The constants of the field at the start of a step (MkFitCore field_at_start: Config::bFieldFromZR(z, r, fit)).
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE Config::BFieldParams const& startField() const {
      return use_fit_b_field ? material.bFieldFit : material.bField;
    }
  };

  struct Material {
    float bbxi{0}, radl{0};
  };

  // mkfit::TrackerInfo::material_checked(z, r)
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE Material material_checked(const ::mkfitdev::MaterialView& mv, float z, float r) {
    const float zpos = z * mv.facZ, rpos = r * mv.facR;
    Material m;
    // compared before the conversion, which truncates towards zero and is undefined for NaN and out of range values
    if (zpos > -1.f && zpos < mv.nBinsZ && rpos > -1.f && rpos < mv.nBinsR) {
      const int zbin = zpos, rbin = rpos;
      m.bbxi = mv.bbxi[zbin * mv.nBinsR + rbin];
      m.radl = mv.radl[zbin * mv.nBinsR + rbin];
    }
    return m;
  }

}  // namespace mkfitdev::prop

#endif
