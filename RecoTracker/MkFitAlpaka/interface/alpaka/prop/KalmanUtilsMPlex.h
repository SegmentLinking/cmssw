#ifndef RecoTracker_MkFitAlpaka_interface_alpaka_prop_KalmanUtilsMPlex_h
#define RecoTracker_MkFitAlpaka_interface_alpaka_prop_KalmanUtilsMPlex_h

// The propagation to a plane and the Kalman operation on it as sequences of the steps of PlaneSteps.h (MkFitCore
// PropagationMPlexPlane.cc, KalmanUtilsMPlex.cc, FinalFit.cc), templated on N; the CPE hook is a functor.

#include <cmath>

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "RecoTracker/MkFitAlpaka/interface/math/Config.h"
#include "RecoTracker/MkFitAlpaka/interface/matriplex/MatriplexBackend.h"
#include "RecoTracker/MkFitAlpaka/interface/matriplex/MatriplexCommon.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/prop/PlaneSteps.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/prop/PropagationFlags.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/prop/PropagationMPlex.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev {

  enum KalmanFilterOperation { KFO_Calculate_Chi2 = 1, KFO_Update_Params = 2, KFO_Local_Cov = 4 };

  // CPE hook (doCPE + cpe_corr_func), see plane::measurement_cpe
  struct NoCpe {
    static constexpr bool enabled = false;
    ALPAKA_FN_HOST_ACC bool operator()(int, const float (&)[6], float (&)[5]) const { return false; }
  };

  // LocalStatesOut (final_fit::LocalStatesOut): optional outputs of the plane-local update in the module's local
  // frame (q/p, dx/dz, dy/dz, x, y): the predicted and the updated state and the sign of the local z momentum (the
  // fit's outer state and per-hit states).
  template <idx_t N>
  struct LocalStatesOut {
    MPlex5V<N>* predPar = nullptr;
    MPlex5S<N>* predErr = nullptr;
    MPlex5V<N>* updPar = nullptr;
    MPlex5S<N>* updErr = nullptr;
    MPlexQI<N>* pzSign = nullptr;
    // the measurement in the local frame (x, y and covariance, after the CPE): the final fit's outlier test
    MPlex2V<N>* measPar = nullptr;
    MPlex2S<N>* measErr = nullptr;
  };

  template <idx_t N>
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void kalmanCheckChargeFlip(MPlexLV<N>& outPar, MPlexQI<N>& Chg, int N_proc) {
    MPLEX_SIMD
    for (int n = 0; n < N; ++n) {
      if (n < N_proc && outPar.At(n, 3, 0) < 0) {
        Chg.At(n, 0, 0) = -Chg.At(n, 0, 0);
        outPar.At(n, 3, 0) = -outPar.At(n, 3, 0);
      }
    }
  }

  //============================================================================
  // Propagation to a plane: PropagationMPlexPlane.cc and, with the final fit's PropagationFlags, FinalFit.cc
  //============================================================================

  namespace final_fit {

    using namespace plane;

    // field_at_mid: the field at the chord midpoint between the start state and at
    template <idx_t N>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void field_at_mid(const TrackRef<N>& in,
                                                          const MPlexLV<N>& at,
                                                          const PropagationFlags& pf,
                                                          FieldAt<N>& f) {
      MPLEX_SIMD
      for (int n = 0; n < N; ++n) {
        f.b[n] = propdetail::bFieldFromZXY(pf,
                                           0.5f * (in.par(n, 2, 0) + at(n, 2, 0)),
                                           0.5f * (in.par(n, 0, 0) + at(n, 0, 0)),
                                           0.5f * (in.par(n, 1, 0) + at(n, 1, 0)));
        f.kinv[n] = (in.chg(n, 0, 0) < 0 ? Const::sol_over_100 : -Const::sol_over_100) * f.b[n];
      }
    }

    // Where the first solve has no root: the straight line, 0 where that is not finite either
    template <idx_t N>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void path_finite(const TrackRef<N>& in, PathSolve<N>& p) {
      MPLEX_SIMD
      for (int n = 0; n < N; ++n) {
        if (n < in.n_proc && !isFinite(p.s[n]))
          p.s[n] = isFinite(p.s_line[n]) ? p.s_line[n] : 0.f;
      }
    }

    // helix_step: the path solve, the field re-sampled after each drift of the refinement with b_field_at_mid, the drift
    // onto the plane and, if J is given, its Jacobian
    template <idx_t N>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void helix_step(const TrackRef<N>& in,
                                                        const PlaneRef<N>& pl,
                                                        const PropagationFlags& pf,
                                                        MPlexLV<N>& outPar,
                                                        MPlexQF<N>& s,
                                                        MPlexLL<N>* J) {
      FieldAt<N> f;
      field_at_start(in, pf, f);
      StartTrig<N> t;
      start_trig(in, t);
      PathSolve<N> p;
      path_init(in, t, pl, f, p);
      if (pf.final_fit)
        path_finite(in, p);
      for (int i = 0; i < Config::nSStepsInProp2Plane - 1; ++i) {
        MPlexLV<N> at(0.0f);
        drift(in, t, f, p.s, at);
        if (pf.use_param_b_field && pf.b_field_at_mid)
          field_at_mid(in, at, pf, f);
        path_refine_from(in, t, pl, f, at, p);
      }
      path_close(in, p);
      drift(in, t, f, p.s, outPar);
      if (J)
        jacobian(in, t, outPar, f, p.s, *J);
      s = p.s;
    }

    // Half of the radial-field kick over the step from in to at
    template <idx_t N>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void half_kick(const TrackRef<N>& in,
                                                       const MPlexLV<N>& at,
                                                       const PropagationFlags& pf,
                                                       MPlexQF<N>& halfD) {
      MPLEX_SIMD
      for (int n = 0; n < N; ++n)
        halfD[n] = 0.5f * propdetail::brDeltaRPphi(in.par, at, in.chg, pf.material.bFieldFit, n);
    }

    template <idx_t N>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void apply_kick(MPlexLV<N>& par, const MPlexQF<N>& halfD, const int N_proc) {
      MPLEX_SIMD
      for (int n = 0; n < N_proc; ++n)
        propdetail::applyDpPhi(par, halfD[n], n);
    }

    // step_to_plane: the helix step, with radial_field_corr half of the kick of the uncorrected step before it and half
    // after it; the Jacobian is that of the helix step
    template <idx_t N>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void step_to_plane(const TrackRef<N>& in,
                                                           const PlaneRef<N>& pl,
                                                           const PropagationFlags& pf,
                                                           MPlexLV<N>& outPar,
                                                           MPlexQF<N>& s,
                                                           MPlexLL<N>* J) {
      if (pf.use_param_b_field && pf.use_fit_b_field && pf.radial_field_corr) {
        MPlexLV<N> par0(0.0f);
        MPlexQF<N> s0(0.0f), halfD;
        helix_step<N>(in, pl, pf, par0, s0, nullptr);
        half_kick(in, par0, pf, halfD);
        MPlexLV<N> parH = in.par;
        apply_kick(parH, halfD, in.n_proc);
        helix_step(TrackRef<N>{parH, in.chg, in.n_proc}, pl, pf, outPar, s, J);
        apply_kick(outPar, halfD, in.n_proc);
      } else {
        helix_step(in, pl, pf, outPar, s, J);
      }
    }

    // finish_on_plane: transport_cov, the material at the destination and finish. matRadl / matBbxi: the module's own
    // material (material_per_module) in place of the grid; msRefP: final_fit::Pass::ms_ref_p.
    template <idx_t N>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void finish_on_plane(const TrackRef<N>& in,
                                                             const MPlexLS<N>& inErr,
                                                             const MPlexHV<N>& plNrm,
                                                             const MPlexLL<N>& J,
                                                             const MPlexQF<N>& s,
                                                             MPlexLS<N>& outErr,
                                                             MPlexLV<N>& outPar,
                                                             const MPlexQI<N>& outFailFlag,
                                                             const PropagationFlags& pf,
                                                             const MPlexQI<N>* noMatEffPtr,
                                                             const MPlexQF<N>* matRadl,
                                                             const MPlexQF<N>* matBbxi,
                                                             const MPlexQF<N>* msRefP) {
      transport_cov(J, inErr, outErr);

      if (pf.apply_material) {
        MaterialAt<N> m;
        if (matRadl && matBbxi)
          material_given(*matRadl, *matBbxi, noMatEffPtr, in.n_proc, m);
        else
          material_grid(pf, outPar, noMatEffPtr, in.n_proc, m);
        // eloss_by_pass: the direction of the pass in place of the step's path length
        if (pf.eloss_by_pass)
          eloss_sign_from_path(MPlexQF<N>(pf.eloss_outward ? 1.f : -1.f), noMatEffPtr, in.n_proc, m);
        else
          eloss_sign_from_path(s, noMatEffPtr, in.n_proc, m);
        apply_material(m, plNrm, outErr, outPar, in.n_proc, msRefP);
      }

      finish(in, inErr, outFailFlag, outPar, outErr);
    }

    // fixed_length_sub_step: one sub-step of path length step (per lane; 0 = no move), parameters only, with the field
    // model of a full step
    template <idx_t N>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void fixed_length_sub_step(
        MPlexLV<N>& par, const MPlexQI<N>& chg, const MPlexQF<N>& step, const int N_proc, const PropagationFlags& pf) {
      const TrackRef<N> in{par, chg, N_proc};
      FieldAt<N> f;
      field_at_start(in, pf, f);
      StartTrig<N> t;
      start_trig(in, t);
      MPlexLV<N> p1(0.0f);
      drift(in, t, f, step, p1);
      if (pf.use_param_b_field && pf.b_field_at_mid) {
        field_at_mid(in, p1, pf, f);
        drift(in, t, f, step, p1);
      }
      if (pf.use_param_b_field && pf.use_fit_b_field && pf.radial_field_corr) {
        MPlexQF<N> halfD;
        half_kick(in, p1, pf, halfD);
        MPlexLV<N> ph = par;
        apply_kick(ph, halfD, N_proc);
        const TrackRef<N> inh{ph, chg, N_proc};
        start_trig(inh, t);
        drift(inh, t, f, step, p1);
        apply_kick(p1, halfD, N_proc);
      }
      squashPhiMPlex(p1, N_proc);
      par = p1;
    }

    // propagate_sub_steps: nSub sub-steps (parameters only) on the lanes with split, one step on the others; the
    // covariance with the whole-step Jacobian, the material at the destination
    template <idx_t N>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void propagate_sub_steps(const MPlexLS<N>& inErr,
                                                                 const MPlexLV<N>& inPar,
                                                                 const MPlexQI<N>& inChg,
                                                                 const MPlexHV<N>& plPnt,
                                                                 const MPlexHV<N>& plNrm,
                                                                 MPlexLS<N>& outErr,
                                                                 MPlexLV<N>& outPar,
                                                                 MPlexQI<N>& outFailFlag,
                                                                 const int N_proc,
                                                                 const PropagationFlags& pf,
                                                                 const int nSub,
                                                                 const bool (&split)[N],
                                                                 const MPlexQI<N>* noMatEffPtr,
                                                                 const MPlexQF<N>* matRadl,
                                                                 const MPlexQF<N>* matBbxi,
                                                                 const MPlexQF<N>* msRefP) {
      const TrackRef<N> in{inPar, inChg, N_proc};
      const PlaneRef<N> pl{plPnt, plNrm};
      outFailFlag.setVal(0);

      FieldAt<N> f;
      field_at_start(in, pf, f);
      StartTrig<N> t;
      start_trig(in, t);

      // the first nSub - 1 sub-steps: equal parts of the first path estimate (first_path_estimate)
      PathSolve<N> p;
      path_init(in, t, pl, f, p);
      path_finite(in, p);
      MPlexQF<N> step, sTot(0.0f);
      MPLEX_SIMD
      for (int n = 0; n < N; ++n)
        step[n] = (n < N_proc && split[n]) ? p.s[n] / nSub : 0.f;
      MPlexLV<N> par = inPar;
      for (int ks = 1; ks < nSub; ++ks) {
        fixed_length_sub_step(par, inChg, step, N_proc, pf);
        MPLEX_SIMD
        for (int n = 0; n < N; ++n)
          sTot[n] += step[n];
      }

      // the last sub-step onto the plane, parameters only
      MPlexQF<N> sLast(0.0f);
      step_to_plane<N>(TrackRef<N>{par, inChg, N_proc}, pl, pf, outPar, sLast, nullptr);
      MPLEX_SIMD
      for (int n = 0; n < N; ++n)
        sTot[n] += sLast[n];

      // the Jacobian of one step from the start over the accumulated path length, in the field of the whole step
      if (pf.use_param_b_field && pf.b_field_at_mid)
        field_at_mid(in, outPar, pf, f);
      MPlexLV<N> parJ(0.0f);
      MPlexLL<N> errorProp(0.0f);
      drift(in, t, f, sTot, parJ);
      jacobian(in, t, parJ, f, sTot, errorProp);

      finish_on_plane(
          in, inErr, plNrm, errorProp, sTot, outErr, outPar, outFailFlag, pf, noMatEffPtr, matRadl, matBbxi, msRefP);
    }

  }  // namespace final_fit

  // propagateHelixToPlaneMPlex, with the final fit's flags final_fit::propagate
  template <idx_t N>
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void propagateHelixToPlaneMPlex(const MPlexLS<N>& inErr,
                                                                      const MPlexLV<N>& inPar,
                                                                      const MPlexQI<N>& inChg,
                                                                      const MPlexHV<N>& plPnt,
                                                                      const MPlexHV<N>& plNrm,
                                                                      MPlexLS<N>& outErr,
                                                                      MPlexLV<N>& outPar,
                                                                      MPlexQI<N>& outFailFlag,
                                                                      const int N_proc,
                                                                      const PropagationFlags& pflags,
                                                                      const MPlexQI<N>* noMatEffPtr = nullptr,
                                                                      const MPlexQF<N>* matRadl = nullptr,
                                                                      const MPlexQF<N>* matBbxi = nullptr,
                                                                      const MPlexQF<N>* msRefP = nullptr) {
    const plane::TrackRef<N> in{inPar, inChg, N_proc};
    MPlexLL<N> errorProp(0.0f);
    MPlexQF<N> s(0.0f);
    outFailFlag.setVal(0);

    final_fit::step_to_plane(in, plane::PlaneRef<N>{plPnt, plNrm}, pflags, outPar, s, &errorProp);
    final_fit::finish_on_plane(
        in, inErr, plNrm, errorProp, s, outErr, outPar, outFailFlag, pflags, noMatEffPtr, matRadl, matBbxi, msRefP);
  }

  //============================================================================
  // kalmanOperationPlaneLocal, with joseph and localStates final_fit::update_on_plane. bField: the field constants for
  // use_param_b_field. kPredOut: localStates may ask for the predicted state and the measurement.
  //============================================================================

  template <idx_t N, typename TCpe = NoCpe, bool kPredOut = false>
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void kalmanOperationPlaneLocal(const int kfOp,
                                                                     const MPlexLS<N>& psErr,
                                                                     const MPlexLV<N>& psPar,
                                                                     const MPlexQI<N>& inChg,
                                                                     const MPlexHS<N>& msErr,
                                                                     const MPlexHV<N>& msPar,
                                                                     const MPlexHV<N>& plNrm,
                                                                     const MPlexHV<N>& plDir,
                                                                     const MPlexHV<N>& plPnt,
                                                                     MPlexLS<N>& outErr,
                                                                     MPlexLV<N>& outPar,
                                                                     MPlexQF<N>& outChi2,
                                                                     const int N_proc,
                                                                     const TCpe& cpe = TCpe{},
                                                                     const bool use_param_b_field = false,
                                                                     const Config::BFieldParams& bField = {},
                                                                     const LocalStatesOut<N>* localStates = nullptr,
                                                                     const bool joseph = false) {
    using namespace plane;

    const TrackRef<N> pred{psPar, inChg, N_proc};
    const PlaneRef<N> pl{plPnt, plNrm};

    MPlexQF<N> bFld;
    local_field(pred, bField, use_param_b_field, bFld);

    LocalPred<N> L;
    to_local(pred, psErr, pl, plDir, bFld, L);

    LocalMeas<N> M;
    measurement(L, msPar, msErr, plPnt, M);
    if constexpr (TCpe::enabled)
      measurement_cpe(cpe, L, M);

    Residual<N> R;
    residual(L, M, R);

    if (kfOp & KFO_Calculate_Chi2)
      chi2(R, outChi2);

    if (kfOp & KFO_Update_Params) {
      LocalUpd<N> U;
      if (joseph)
        update_joseph(L, M, R, U);
      else
        update(L, R, U);
      if (localStates) {
        if constexpr (kPredOut) {
          if (localStates->predPar)
            *localStates->predPar = L.lp;
          if (localStates->predErr)
            *localStates->predErr = L.err;
          if (localStates->measPar)
            *localStates->measPar = M.par;
          if (localStates->measErr)
            *localStates->measErr = M.err;
        }
        if (localStates->updPar)
          *localStates->updPar = U.lp;
        if (localStates->updErr)
          *localStates->updErr = U.err;
        if (localStates->pzSign)
          *localStates->pzSign = L.pz_sign;
      }
      to_global(U, L, pl, inChg, bFld, outPar, outErr);
    }
  }

  //============================================================================
  // The final fit's propagation and update (FinalFit.cc)
  //============================================================================

  namespace final_fit {

    // The Kalman update of the predicted state (psErr, psPar) with the hits, and its chi2.
    template <idx_t N, typename TCpe, bool kPredOut = false>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void update_on_plane(const MPlexLS<N>& psErr,
                                                             const MPlexLV<N>& psPar,
                                                             const MPlexQI<N>& inChg,
                                                             const MPlexHS<N>& msErr,
                                                             const MPlexHV<N>& msPar,
                                                             const MPlexHV<N>& plNrm,
                                                             const MPlexHV<N>& plDir,
                                                             const MPlexHV<N>& plPnt,
                                                             MPlexLS<N>& outErr,
                                                             MPlexLV<N>& outPar,
                                                             MPlexQF<N>& outChi2,
                                                             const int N_proc,
                                                             const PropagationFlags& pflags,
                                                             const TCpe& cpe,
                                                             const LocalStatesOut<N>* localStates) {
      kalmanOperationPlaneLocal<N, TCpe, kPredOut>(KFO_Calculate_Chi2 | KFO_Update_Params | KFO_Local_Cov,
                                                   psErr,
                                                   psPar,
                                                   inChg,
                                                   msErr,
                                                   msPar,
                                                   plNrm,
                                                   plDir,
                                                   plPnt,
                                                   outErr,
                                                   outPar,
                                                   outChi2,
                                                   N_proc,
                                                   cpe,
                                                   pflags.use_param_b_field,
                                                   pflags.startField(),
                                                   localStates,
                                                   pflags.final_fit);
    }

    // final_fit::Pass is pflags (eloss_by_pass / eloss_outward), nSub and msRefP. kSubSteps = false keeps the
    // sub-step code out of the kernels of passes that never sub-step (registers); kPredOut: kalmanOperationPlaneLocal.
    template <idx_t N, typename TCpe = NoCpe, bool kSubSteps = true, bool kPredOut = false>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void propagate_update(const MPlexLS<N>& psErr,
                                                              const MPlexLV<N>& psPar,
                                                              MPlexQI<N>& Chg,
                                                              const MPlexHS<N>& msErr,
                                                              const MPlexHV<N>& msPar,
                                                              const MPlexHV<N>& plNrm,
                                                              const MPlexHV<N>& plDir,
                                                              const MPlexHV<N>& plPnt,
                                                              MPlexLS<N>& outErr,
                                                              MPlexLV<N>& outPar,
                                                              MPlexQI<N>& outFailFlag,
                                                              MPlexQF<N>& outChi2,
                                                              const int N_proc,
                                                              const PropagationFlags& pflags,
                                                              const int nSub,
                                                              const MPlexQI<N>* noMatEffPtr = nullptr,
                                                              const TCpe& cpe = TCpe{},
                                                              const MPlexQF<N>* matRadl = nullptr,
                                                              const MPlexQF<N>* matBbxi = nullptr,
                                                              const MPlexQF<N>* msRefP = nullptr,
                                                              const LocalStatesOut<N>* localStates = nullptr) {
      MPlexLS<N> propErr;
      MPlexLV<N> propPar;
      bool any_split = false;
      if constexpr (kSubSteps) {
        // Sub-steps for the lanes not yet on their plane.
        bool split[N];
        for (int i = 0; i < N; ++i)
          split[i] = false;
        if (nSub > 1) {
          for (int i = 0; i < N_proc; ++i) {
            const float d = (plPnt.constAt(i, 0, 0) - psPar.constAt(i, 0, 0)) * plNrm.constAt(i, 0, 0) +
                            (plPnt.constAt(i, 1, 0) - psPar.constAt(i, 1, 0)) * plNrm.constAt(i, 1, 0) +
                            (plPnt.constAt(i, 2, 0) - psPar.constAt(i, 2, 0)) * plNrm.constAt(i, 2, 0);
            if (d != 0.f) {
              split[i] = true;
              any_split = true;
            }
          }
        }
        if (any_split)
          propagate_sub_steps(psErr,
                              psPar,
                              Chg,
                              plPnt,
                              plNrm,
                              propErr,
                              propPar,
                              outFailFlag,
                              N_proc,
                              pflags,
                              nSub,
                              split,
                              noMatEffPtr,
                              matRadl,
                              matBbxi,
                              msRefP);
      }
      if (!any_split)
        propagateHelixToPlaneMPlex(psErr,
                                   psPar,
                                   Chg,
                                   plPnt,
                                   plNrm,
                                   propErr,
                                   propPar,
                                   outFailFlag,
                                   N_proc,
                                   pflags,
                                   noMatEffPtr,
                                   matRadl,
                                   matBbxi,
                                   msRefP);
      update_on_plane<N, TCpe, kPredOut>(propErr,
                                         propPar,
                                         Chg,
                                         msErr,
                                         msPar,
                                         plNrm,
                                         plDir,
                                         plPnt,
                                         outErr,
                                         outPar,
                                         outChi2,
                                         N_proc,
                                         pflags,
                                         cpe,
                                         localStates);
      kalmanCheckChargeFlip(outPar, Chg, N);
    }

    // Two-filter smoother on one module plane: combine two independent local estimates of the same state (the
    // forward updated and the backward predicted one): xs = xf + Cf S^-1 (xb - xf), Cs = Cf S^-1 Cb (computed in Joseph
    // form), S = Cf + Cb.
    // ok = 0 where S is not positive definite (a pivot of its Cholesky factorisation is not positive; a full test,
    // not only of the diagonal).
    template <idx_t N>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void smooth_local_states(const MPlex5V<N>& xf,
                                                                 const MPlex5S<N>& cf,
                                                                 const MPlex5V<N>& xb,
                                                                 const MPlex5S<N>& cb,
                                                                 MPlex5V<N>& xs,
                                                                 MPlex5S<N>& cs,
                                                                 MPlexQI<N>& ok,
                                                                 const int N_proc) {
      // S = Cf + Cb = L L^T (Cholesky, L = chol).  With Yf = L^-1 Cf (yFwd) and z = L^-1 (xb - xf) (zRes):
      //   xs = xf + Cf S^-1 (xb - xf) = xf + Yf^T z,
      //   Cs = (I - K) Cf (I - K)^T + K Cb K^T with the gain K = Cf S^-1 (Joseph form; equal to Cf S^-1 Cb).
      // Cs as a sum of two congruences, not Cf - Cf S^-1 Cf, so no cancellation when Cb << Cf, and positive
      // semi-definite also in single precision.  Every innermost loop runs over the N lanes; the elements of the
      // symmetric inputs are read through row pointers taken outside them.
      constexpr int D = 5;
      float chol[D][D][N];      // L, lower triangle
      float cholInvDiag[D][N];  // 1 / L(j, j)
      float acc[N];             // per-lane accumulator
      MPLEX_SIMD
      for (int n = 0; n < N; ++n)
        ok(n, 0, 0) = 1;
      for (int j = 0; j < D; ++j) {
        const float* cfJJ = &cf.constAt(0, j, j);
        const float* cbJJ = &cb.constAt(0, j, j);
        MPLEX_SIMD
        for (int n = 0; n < N; ++n)
          acc[n] = cfJJ[n] + cbJJ[n];
        for (int k = 0; k < j; ++k) {
          MPLEX_SIMD
          for (int n = 0; n < N; ++n)
            acc[n] -= chol[j][k][n] * chol[j][k][n];
        }
        MPLEX_SIMD
        for (int n = 0; n < N; ++n) {
          ok(n, 0, 0) &= acc[n] > 0.f;
          acc[n] = acc[n] > 1.e-30f ? acc[n] : 1.e-30f;
        }
        MPLEX_SIMD
        for (int n = 0; n < N; ++n) {
          chol[j][j][n] = std::sqrt(acc[n]);
          cholInvDiag[j][n] = 1.f / chol[j][j][n];
        }
        for (int i = j + 1; i < D; ++i) {
          const float* cfIJ = &cf.constAt(0, i, j);
          const float* cbIJ = &cb.constAt(0, i, j);
          MPLEX_SIMD
          for (int n = 0; n < N; ++n)
            acc[n] = cfIJ[n] + cbIJ[n];
          for (int k = 0; k < j; ++k) {
            MPLEX_SIMD
            for (int n = 0; n < N; ++n)
              acc[n] -= chol[i][k][n] * chol[j][k][n];
          }
          MPLEX_SIMD
          for (int n = 0; n < N; ++n)
            chol[i][j][n] = acc[n] * cholInvDiag[j][n];
        }
      }

      // forward substitution L y = b for b = xb - xf and the five columns of Cf
      float zRes[D][N], yFwd[D][D][N];
      for (int i = 0; i < D; ++i) {
        const float* xbI = &xb.constAt(0, i, 0);
        const float* xfI = &xf.constAt(0, i, 0);
        MPLEX_SIMD
        for (int n = 0; n < N; ++n)
          zRes[i][n] = xbI[n] - xfI[n];
        for (int k = 0; k < i; ++k) {
          MPLEX_SIMD
          for (int n = 0; n < N; ++n)
            zRes[i][n] -= chol[i][k][n] * zRes[k][n];
        }
        MPLEX_SIMD
        for (int n = 0; n < N; ++n)
          zRes[i][n] *= cholInvDiag[i][n];
      }
      for (int c = 0; c < D; ++c)
        for (int i = 0; i < D; ++i) {
          const float* cfIC = &cf.constAt(0, i, c);
          MPLEX_SIMD
          for (int n = 0; n < N; ++n)
            yFwd[i][c][n] = cfIC[n];
          for (int k = 0; k < i; ++k) {
            MPLEX_SIMD
            for (int n = 0; n < N; ++n)
              yFwd[i][c][n] -= chol[i][k][n] * yFwd[k][c][n];
          }
          MPLEX_SIMD
          for (int n = 0; n < N; ++n)
            yFwd[i][c][n] *= cholInvDiag[i][n];
        }

      for (int i = 0; i < D; ++i) {
        const float* xfI = &xf.constAt(0, i, 0);
        MPLEX_SIMD
        for (int n = 0; n < N; ++n)
          acc[n] = xfI[n];
        for (int k = 0; k < D; ++k) {
          MPLEX_SIMD
          for (int n = 0; n < N; ++n)
            acc[n] += yFwd[k][i][n] * zRes[k][n];
        }
        float* xsI = &xs.At(0, i, 0);
        MPLEX_SIMD
        for (int n = 0; n < N; ++n)
          xsI[n] = acc[n];
      }

      // the gain, K^T = S^-1 Cf, by back substitution L^T K^T = Yf
      float gainT[D][D][N];
      for (int c = 0; c < D; ++c)
        for (int i = D - 1; i >= 0; --i) {
          MPLEX_SIMD
          for (int n = 0; n < N; ++n)
            acc[n] = yFwd[i][c][n];
          for (int k = i + 1; k < D; ++k) {
            MPLEX_SIMD
            for (int n = 0; n < N; ++n)
              acc[n] -= chol[k][i][n] * gainT[k][c][n];
          }
          MPLEX_SIMD
          for (int n = 0; n < N; ++n)
            gainT[i][c][n] = acc[n] * cholInvDiag[i][n];
        }
      // fwdTerm = (I - K) Cf and gainCb = K Cb, with K(i, m) = gainT(m, i)
      float fwdTerm[D][D][N], gainCb[D][D][N];
      for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) {
          const float* cfIJ = &cf.constAt(0, i, j);
          MPLEX_SIMD
          for (int n = 0; n < N; ++n) {
            fwdTerm[i][j][n] = cfIJ[n];
            gainCb[i][j][n] = 0.f;
          }
          for (int m = 0; m < D; ++m) {
            const float* cfMJ = &cf.constAt(0, m, j);
            const float* cbMJ = &cb.constAt(0, m, j);
            MPLEX_SIMD
            for (int n = 0; n < N; ++n) {
              fwdTerm[i][j][n] -= gainT[m][i][n] * cfMJ[n];
              gainCb[i][j][n] += gainT[m][i][n] * cbMJ[n];
            }
          }
        }
      // Cs = fwdTerm (I - K)^T + gainCb K^T
      for (int i = 0; i < D; ++i)
        for (int j = 0; j <= i; ++j) {
          MPLEX_SIMD
          for (int n = 0; n < N; ++n)
            acc[n] = fwdTerm[i][j][n];
          for (int m = 0; m < D; ++m) {
            MPLEX_SIMD
            for (int n = 0; n < N; ++n)
              acc[n] += (gainCb[i][m][n] - fwdTerm[i][m][n]) * gainT[m][j][n];
          }
          float* csIJ = &cs.At(0, i, j);
          MPLEX_SIMD
          for (int n = 0; n < N; ++n)
            csIJ[n] = acc[n];
        }
    }

  }  // namespace final_fit

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev

#endif
