#ifndef RecoTracker_MkFitAlpaka_src_alpaka_prop_KalmanUtilsMPlex_h
#define RecoTracker_MkFitAlpaka_src_alpaka_prop_KalmanUtilsMPlex_h

// Portable transliteration of the plane-local MkFitCore Kalman operations of the Phase-2 LST step (KalmanUtilsMPlex,
// PlaneSteps.h, FinalFit.cc's update): same names and argument order, templated on N; the CPE hook is a functor.

#include <cmath>

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "RecoTracker/MkFitAlpaka/interface/math/Config.h"
#include "RecoTracker/MkFitAlpaka/interface/matriplex/MatriplexBackend.h"
#include "RecoTracker/MkFitAlpaka/interface/matriplex/MatriplexCommon.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/prop/PropagationMPlex.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev {

  enum KalmanFilterOperation { KFO_Calculate_Chi2 = 1, KFO_Update_Params = 2, KFO_Local_Cov = 4 };

  // CPE hook (doCPE + cpe_corr_func, plane::measurement_cpe): ltp = local (q/p, dxdz, dydz, x, y, pz sign), lh = local
  // (x, y, exx, exy, eyy) of the hit; operator() returns true to replace the slot's projected hit, as measurement_cpe.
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

  namespace kalmandetail {

    template <idx_t N>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void MultResidualsAdd(const MPlex52<N>& A,
                                                              const MPlex5V<N>& B,
                                                              const MPlex2V<N>& C,
                                                              MPlex5V<N>& D) {
      // outPar = psPar + kalmanGain*(dPar)
      //   D    =   B         A         C
      typedef float T;
      const T* a = A.fArray;
      const T* b = B.fArray;
      const T* c = C.fArray;
      T* d = D.fArray;

      for (idx_t n = 0; n < N; ++n) {
        d[0 * N + n] = b[0 * N + n] + a[0 * N + n] * c[0 * N + n] + a[1 * N + n] * c[1 * N + n];
        d[1 * N + n] = b[1 * N + n] + a[2 * N + n] * c[0 * N + n] + a[3 * N + n] * c[1 * N + n];
        d[2 * N + n] = b[2 * N + n] + a[4 * N + n] * c[0 * N + n] + a[5 * N + n] * c[1 * N + n];
        d[3 * N + n] = b[3 * N + n] + a[6 * N + n] * c[0 * N + n] + a[7 * N + n] * c[1 * N + n];
        d[4 * N + n] = b[4 * N + n] + a[8 * N + n] * c[0 * N + n] + a[9 * N + n] * c[1 * N + n];
      }
    }

    template <idx_t N>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void Chi2Similarity(const MPlex2V<N>& A,  //resPar
                                                            const MPlex2S<N>& C,  //resErr
                                                            MPlexQF<N>& D)        //outChi2
    {
      // outChi2 = (resPar) * resErr * (resPar)
      //   D     =    A      *    C   *      A
      typedef float T;
      const T* a = A.fArray;
      const T* c = C.fArray;
      T* d = D.fArray;

      for (idx_t n = 0; n < N; ++n) {
        d[0 * N + n] = c[0 * N + n] * a[0 * N + n] * a[0 * N + n] + c[2 * N + n] * a[1 * N + n] * a[1 * N + n] +
                       2 * (c[1 * N + n] * a[1 * N + n] * a[0 * N + n]);
      }
    }

    // C = A * B, C is 2x3, A is 2x3 (first two rows of a 3x3 rotation), B is 3x3 sym
    template <idx_t N, class T1, class T2>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void ProjectResErr(const T1& A, const T2& B, MPlex2H<N>& C) {
      typedef float T;
      const T* a = A.fArray;
      const T* b = B.fArray;
      T* c = C.fArray;

      MPLEX_SIMD
      for (int n = 0; n < N; ++n) {
        c[0 * N + n] = a[0 * N + n] * b[0 * N + n] + a[1 * N + n] * b[1 * N + n] + a[2 * N + n] * b[3 * N + n];
        c[1 * N + n] = a[0 * N + n] * b[1 * N + n] + a[1 * N + n] * b[2 * N + n] + a[2 * N + n] * b[4 * N + n];
        c[2 * N + n] = a[0 * N + n] * b[3 * N + n] + a[1 * N + n] * b[4 * N + n] + a[2 * N + n] * b[5 * N + n];
        c[3 * N + n] = a[3 * N + n] * b[0 * N + n] + a[4 * N + n] * b[1 * N + n] + a[5 * N + n] * b[3 * N + n];
        c[4 * N + n] = a[3 * N + n] * b[1 * N + n] + a[4 * N + n] * b[2 * N + n] + a[5 * N + n] * b[4 * N + n];
        c[5 * N + n] = a[3 * N + n] * b[3 * N + n] + a[4 * N + n] * b[4 * N + n] + a[5 * N + n] * b[5 * N + n];
      }
    }

    // C = B * A^T, C is 2x2 sym, A is 2x3 (A^T is 3x2), B is 2x3
    template <idx_t N, class T1>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void ProjectResErrTransp(const T1& A, const MPlex2H<N>& B, MPlex2S<N>& C) {
      typedef float T;
      const T* a = A.fArray;
      const T* b = B.fArray;
      T* c = C.fArray;

      MPLEX_SIMD
      for (int n = 0; n < N; ++n) {
        c[0 * N + n] = b[0 * N + n] * a[0 * N + n] + b[1 * N + n] * a[1 * N + n] + b[2 * N + n] * a[2 * N + n];
        c[1 * N + n] = b[0 * N + n] * a[3 * N + n] + b[1 * N + n] * a[4 * N + n] + b[2 * N + n] * a[5 * N + n];
        c[2 * N + n] = b[3 * N + n] * a[3 * N + n] + b[4 * N + n] * a[4 * N + n] + b[5 * N + n] * a[5 * N + n];
      }
    }

    template <idx_t N>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void RotateVectorOnPlane(const MPlexHH<N>& R,
                                                                 const MPlexHV<N>& A,
                                                                 MPlexHV<N>& B) {
      MPLEX_SIMD
      for (int n = 0; n < N; ++n) {
        B(n, 0, 0) = R(n, 0, 0) * A(n, 0, 0) + R(n, 0, 1) * A(n, 1, 0) + R(n, 0, 2) * A(n, 2, 0);
        B(n, 1, 0) = R(n, 1, 0) * A(n, 0, 0) + R(n, 1, 1) * A(n, 1, 0) + R(n, 1, 2) * A(n, 2, 0);
        B(n, 2, 0) = R(n, 2, 0) * A(n, 0, 0) + R(n, 2, 1) * A(n, 1, 0) + R(n, 2, 2) * A(n, 2, 0);
      }
    }

    template <idx_t N>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void RotateVectorOnPlaneTransp(const MPlexHH<N>& R,
                                                                       const MPlexHV<N>& A,
                                                                       MPlexHV<N>& B) {
      MPLEX_SIMD
      for (int n = 0; n < N; ++n) {
        B(n, 0, 0) = R(n, 0, 0) * A(n, 0, 0) + R(n, 1, 0) * A(n, 1, 0) + R(n, 2, 0) * A(n, 2, 0);
        B(n, 1, 0) = R(n, 0, 1) * A(n, 0, 0) + R(n, 1, 1) * A(n, 1, 0) + R(n, 2, 1) * A(n, 2, 0);
        B(n, 2, 0) = R(n, 0, 2) * A(n, 0, 0) + R(n, 1, 2) * A(n, 1, 0) + R(n, 2, 2) * A(n, 2, 0);
      }
    }

    template <idx_t N, typename T1, typename T2>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void RotateResidualsOnPlane(const T1& R,      //prj - at least MPlex_2_3
                                                                    const T2& A,      //res_glo - at least MPlex_3_1
                                                                    MPlex2V<N>& B) {  //res_loc - MPlex_2_1
      MPLEX_SIMD
      for (int n = 0; n < N; ++n) {
        B(n, 0, 0) = R(n, 0, 0) * A(n, 0, 0) + R(n, 0, 1) * A(n, 1, 0) + R(n, 0, 2) * A(n, 2, 0);
        B(n, 1, 0) = R(n, 1, 0) * A(n, 0, 0) + R(n, 1, 1) * A(n, 1, 0) + R(n, 1, 2) * A(n, 2, 0);
      }
    }

    template <idx_t N>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void JacCCS2Loc(const MPlex55<N>& A, const MPlex56<N>& B, MPlex56<N>& C) {
      typedef float T;
      const T* a = A.fArray;
      const T* b = B.fArray;
      T* c = C.fArray;
#include "JacCCS2Loc.ah"
    }

    template <idx_t N>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void PsErrLoc(const MPlex56<N>& A, const MPlexLS<N>& B, MPlex56<N>& C) {
      // C = A * B
      typedef float T;
      const T* a = A.fArray;
      const T* b = B.fArray;
      T* c = C.fArray;
#include "PsErrLoc.ah"
    }

    template <idx_t N>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void PsErrLocTransp(const MPlex56<N>& B, const MPlex56<N>& A, MPlex5S<N>& C) {
      // C = B * AT;
      typedef float T;
      const T* a = A.fArray;
      const T* b = B.fArray;
      T* c = C.fArray;
#include "PsErrLocTransp.ah"
    }

    template <idx_t N>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void PsErrLocUpd(const MPlex55<N>& A, const MPlex5S<N>& B, MPlex5S<N>& C) {
      // C = A * B;
      typedef float T;
      const T* a = A.fArray;
      const T* b = B.fArray;
      T* c = C.fArray;
#include "PsErrLocUpd.ah"
    }

    template <idx_t N>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void JacLoc2CCS(const MPlex65<N>& A, const MPlex55<N>& B, MPlex65<N>& C) {
      // C = A * B;
      typedef float T;
      const T* a = A.fArray;
      const T* b = B.fArray;
      T* c = C.fArray;
#include "JacLoc2CCS.ah"
    }

    template <idx_t N>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void OutErrCCS(const MPlex65<N>& A, const MPlex5S<N>& B, MPlex65<N>& C) {
      // C = A * B
      typedef float T;
      const T* a = A.fArray;
      const T* b = B.fArray;
      T* c = C.fArray;
#include "OutErrCCS.ah"
    }

    template <idx_t N>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void OutErrCCSTransp(const MPlex65<N>& B, const MPlex65<N>& A, MPlexLS<N>& C) {
      // C = B * AT;
      typedef float T;
      const T* a = A.fArray;
      const T* b = B.fArray;
      T* c = C.fArray;
#include "OutErrCCSTransp.ah"
    }

    // Matriplex::invertCramerSym for 2x2 (MatriplexSym.h CramerInverterSym<T, 2, N>): determinant in double, also
    // returned in determ when given.
    template <idx_t N>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void invertCramerSym(MPlex2S<N>& A, double* determ = nullptr) {
      typedef float TT;
      float* a = A.fArray;
      for (idx_t n = 0; n < N; ++n) {
        // Force determinant calculation in double precision.
        const double det = (double)a[0 * N + n] * a[2 * N + n] - (double)a[1 * N + n] * a[1 * N + n];
        if (determ)
          determ[n] = det;

        const TT s = TT(1) / det;
        const TT tmp = s * a[2 * N + n];
        a[1 * N + n] *= -s;
        a[2 * N + n] = s * a[0 * N + n];
        a[0 * N + n] = tmp;
      }
    }

  }  // namespace kalmandetail

  //============================================================================
  // kalmanOperationPlaneLocal: plane::local_field, to_local, measurement, measurement_cpe, residual, chi2, update
  // (joseph: final_fit update_joseph), to_global. kPredOut: localStates may ask for the predicted state (a template
  // parameter, so that the instantiations without it keep their code).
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
    using namespace kalmandetail;

    MPlexHH<N> rot;
    MPLEX_SIMD
    for (int n = 0; n < N; ++n) {
      rot(n, 0, 0) = plDir(n, 0, 0);
      rot(n, 0, 1) = plDir(n, 1, 0);
      rot(n, 0, 2) = plDir(n, 2, 0);
      rot(n, 1, 0) = plNrm(n, 1, 0) * plDir(n, 2, 0) - plNrm(n, 2, 0) * plDir(n, 1, 0);
      rot(n, 1, 1) = plNrm(n, 2, 0) * plDir(n, 0, 0) - plNrm(n, 0, 0) * plDir(n, 2, 0);
      rot(n, 1, 2) = plNrm(n, 0, 0) * plDir(n, 1, 0) - plNrm(n, 1, 0) * plDir(n, 0, 0);
      rot(n, 2, 0) = plNrm(n, 0, 0);
      rot(n, 2, 1) = plNrm(n, 1, 0);
      rot(n, 2, 2) = plNrm(n, 2, 0);
    }

    // get local parameters
    MPlexHV<N> xd;
    MPLEX_SIMD
    for (int n = 0; n < N; ++n) {
      xd(n, 0, 0) = psPar(n, 0, 0) - plPnt(n, 0, 0);
      xd(n, 1, 0) = psPar(n, 1, 0) - plPnt(n, 1, 0);
      xd(n, 2, 0) = psPar(n, 2, 0) - plPnt(n, 2, 0);
    }
    MPlex2V<N> xlo;
    RotateResidualsOnPlane<N>(rot, xd, xlo);

    MPlexQF<N> sinP, sinT, cosP, cosT, pt;
    MPLEX_SIMD
    for (int n = 0; n < N; ++n) {
      pt(n, 0, 0) = 1.f / psPar(n, 3, 0);
      sinP(n, 0, 0) = std::sin(psPar(n, 4, 0));
      cosP(n, 0, 0) = std::cos(psPar(n, 4, 0));
      sinT(n, 0, 0) = std::sin(psPar(n, 5, 0));
      cosT(n, 0, 0) = std::cos(psPar(n, 5, 0));
    }

    MPlexHV<N> pgl;
    MPLEX_SIMD
    for (int n = 0; n < N; ++n) {
      pgl(n, 0, 0) = cosP(n, 0, 0) * pt(n, 0, 0);
      pgl(n, 1, 0) = sinP(n, 0, 0) * pt(n, 0, 0);
      pgl(n, 2, 0) = cosT(n, 0, 0) * pt(n, 0, 0) / sinT(n, 0, 0);
    }

    MPlexHV<N> plo;
    RotateVectorOnPlane(rot, pgl, plo);
    MPlex5V<N> lp;
    MPLEX_SIMD
    for (int n = 0; n < N; ++n) {
      lp(n, 0, 0) = inChg(n, 0, 0) * psPar(n, 3, 0) * sinT(n, 0, 0);
      lp(n, 1, 0) = plo(n, 0, 0) / plo(n, 2, 0);
      lp(n, 2, 0) = plo(n, 1, 0) / plo(n, 2, 0);
      lp(n, 3, 0) = xlo(n, 0, 0);
      lp(n, 4, 0) = xlo(n, 1, 0);
    }
    MPlexQI<N> pzSign;
    MPLEX_SIMD
    for (int n = 0; n < N; ++n) {
      pzSign(n, 0, 0) = plo(n, 2, 0) > 0.f ? 1 : -1;
    }

    [[maybe_unused]] float cpeHit[N][5];
    [[maybe_unused]] bool cpeOk[N];
    if constexpr (TCpe::enabled) {
      MPLEX_SIMD
      for (int n = 0; n < N; ++n) {
        const float ltp[6] = {lp(n, 0, 0), lp(n, 1, 0), lp(n, 2, 0), lp(n, 3, 0), lp(n, 4, 0), (float)pzSign(n, 0, 0)};
        cpeOk[n] = cpe(n, ltp, cpeHit[n]);
      }
    }

    MPlex56<N> jacCCS2Curv(0.f);
    MPLEX_SIMD
    for (int n = 0; n < N; ++n) {
      jacCCS2Curv(n, 0, 3) = inChg(n, 0, 0) * sinT(n, 0, 0);
      jacCCS2Curv(n, 0, 5) = inChg(n, 0, 0) * cosT(n, 0, 0) * psPar(n, 3, 0);
      jacCCS2Curv(n, 1, 5) = -1.f;
      jacCCS2Curv(n, 2, 4) = 1.f;
      jacCCS2Curv(n, 3, 0) = -sinP(n, 0, 0);
      jacCCS2Curv(n, 3, 1) = cosP(n, 0, 0);
      jacCCS2Curv(n, 4, 0) = -cosP(n, 0, 0) * cosT(n, 0, 0);
      jacCCS2Curv(n, 4, 1) = -sinP(n, 0, 0) * cosT(n, 0, 0);
      jacCCS2Curv(n, 4, 2) = sinT(n, 0, 0);
    }

    MPlexHV<N> un;
    MPlexHV<N> vn;
    MPLEX_SIMD
    for (int n = 0; n < N; ++n) {
      const float abslp00 = std::abs(lp(n, 0, 0));
      vn(n, 2, 0) = std::max(1.e-30f, abslp00 * pt(n, 0, 0));
      un(n, 0, 0) = -pgl(n, 1, 0) * abslp00 / vn(n, 2, 0);
      un(n, 1, 0) = pgl(n, 0, 0) * abslp00 / vn(n, 2, 0);
      un(n, 2, 0) = 0.f;
      vn(n, 0, 0) = -pgl(n, 2, 0) * abslp00 * un(n, 1, 0);
      vn(n, 1, 0) = pgl(n, 2, 0) * abslp00 * un(n, 0, 0);
    }
    MPlexHV<N> u;
    RotateVectorOnPlane(rot, un, u);
    MPlexHV<N> v;
    RotateVectorOnPlane(rot, vn, v);
    MPlex55<N> jacCurv2Loc(0.f);
    MPLEX_SIMD
    for (int n = 0; n < N; ++n) {
      // plane::local_field: the parametrised field at the state when use_param_b_field (bField: the building's or,
      // with use_fit_b_field, the final fit's constants)
      const float bF =
          use_param_b_field
              ? 0.01f * Const::sol * Config::bFieldFromZR(bField, psPar(n, 2, 0), hipo(psPar(n, 0, 0), psPar(n, 1, 0)))
              : 0.01f * Const::sol * Config::Bfield;
      const float qh2 = bF * lp(n, 0, 0);
      const float t1r = std::sqrt(1.f + lp(n, 1, 0) * lp(n, 1, 0) + lp(n, 2, 0) * lp(n, 2, 0)) * pzSign(n, 0, 0);
      const float t2r = t1r * t1r;
      const float t3r = t1r * t2r;
      jacCurv2Loc(n, 0, 0) = 1.f;
      jacCurv2Loc(n, 1, 1) = -u(n, 1, 0) * t2r;
      jacCurv2Loc(n, 1, 2) = v(n, 1, 0) * vn(n, 2, 0) * t2r;
      jacCurv2Loc(n, 2, 1) = u(n, 0, 0) * t2r;
      jacCurv2Loc(n, 2, 2) = -v(n, 0, 0) * vn(n, 2, 0) * t2r;
      jacCurv2Loc(n, 3, 3) = v(n, 1, 0) * t1r;
      jacCurv2Loc(n, 3, 4) = -u(n, 1, 0) * t1r;
      jacCurv2Loc(n, 4, 3) = -v(n, 0, 0) * t1r;
      jacCurv2Loc(n, 4, 4) = u(n, 0, 0) * t1r;
      const float cosz = -vn(n, 2, 0) * qh2;
      const float ui = u(n, 2, 0) * t3r;
      const float vi = v(n, 2, 0) * t3r;
      jacCurv2Loc(n, 1, 3) = -ui * v(n, 1, 0) * cosz;
      jacCurv2Loc(n, 1, 4) = -vi * v(n, 1, 0) * cosz;
      jacCurv2Loc(n, 2, 3) = ui * v(n, 0, 0) * cosz;
      jacCurv2Loc(n, 2, 4) = vi * v(n, 0, 0) * cosz;
    }

    // jacCCS2Loc = jacCurv2Loc*jacCCS2Curv
    MPlex56<N> jacCCS2Loc;
    JacCCS2Loc(jacCurv2Loc, jacCCS2Curv, jacCCS2Loc);

    // local errors
    MPlex5S<N> psErrLoc;
    MPlex56<N> temp56;
    PsErrLoc(jacCCS2Loc, psErr, temp56);
    PsErrLocTransp(temp56, jacCCS2Loc, psErrLoc);

    // local measurement
    MPlexHV<N> md;
    MPLEX_SIMD
    for (int n = 0; n < N; ++n) {
      md(n, 0, 0) = msPar(n, 0, 0) - plPnt(n, 0, 0);
      md(n, 1, 0) = msPar(n, 1, 0) - plPnt(n, 1, 0);
      md(n, 2, 0) = msPar(n, 2, 0) - plPnt(n, 2, 0);
    }
    MPlex2V<N> mslo;
    RotateResidualsOnPlane<N>(rot, md, mslo);
    if constexpr (TCpe::enabled) {
      MPLEX_SIMD
      for (int n = 0; n < N; ++n) {
        if (cpeOk[n]) {
          mslo(n, 0, 0) = cpeHit[n][0];
          mslo(n, 1, 0) = cpeHit[n][1];
        }
      }
    }

    MPlex2V<N> res_loc;  //position residual in local coordinates
    MPLEX_SIMD
    for (int n = 0; n < N; ++n) {
      res_loc(n, 0, 0) = mslo(n, 0, 0) - xlo(n, 0, 0);
      res_loc(n, 1, 0) = mslo(n, 1, 0) - xlo(n, 1, 0);
    }

    MPlex2S<N> msErr_loc;
    MPlex2H<N> temp2Hmsl;
    ProjectResErr<N>(rot, msErr, temp2Hmsl);
    ProjectResErrTransp<N>(rot, temp2Hmsl, msErr_loc);
    if constexpr (TCpe::enabled) {
      MPLEX_SIMD
      for (int n = 0; n < N; ++n) {
        if (cpeOk[n]) {
          msErr_loc(n, 0, 0) = cpeHit[n][2];
          msErr_loc(n, 0, 1) = cpeHit[n][3];
          msErr_loc(n, 1, 1) = cpeHit[n][4];
        }
      }
    }

    MPlex2S<N> resErr_loc;  //covariance sum in local position coordinates
    MPLEX_SIMD
    for (int n = 0; n < N; ++n) {
      resErr_loc(n, 0, 0) = psErrLoc(n, 3, 3) + msErr_loc(n, 0, 0);
      resErr_loc(n, 0, 1) = psErrLoc(n, 3, 4) + msErr_loc(n, 0, 1);
      resErr_loc(n, 1, 1) = psErrLoc(n, 4, 4) + msErr_loc(n, 1, 1);
    }

    //invert the 2x2 matrix
    invertCramerSym(resErr_loc);

    if (kfOp & KFO_Calculate_Chi2) {
      Chi2Similarity(res_loc, resErr_loc, outChi2);
    }

    if (kfOp & KFO_Update_Params) {
      MPlex52<N> K;  // kalman gain
      MPLEX_SIMD
      for (int n = 0; n < N; ++n) {
        for (int j = 0; j < 5; ++j) {
          K(n, j, 0) = resErr_loc(n, 0, 0) * psErrLoc(n, j, 3) + resErr_loc(n, 0, 1) * psErrLoc(n, j, 4);
          K(n, j, 1) = resErr_loc(n, 0, 1) * psErrLoc(n, j, 3) + resErr_loc(n, 1, 1) * psErrLoc(n, j, 4);
        }
      }

      MPlex5V<N> lp_upd;
      MultResidualsAdd(K, lp, res_loc, lp_upd);

      MPlex55<N> ImKH(0.f);
      MPLEX_SIMD
      for (int n = 0; n < N; ++n) {
        for (int j = 0; j < 5; ++j) {
          ImKH(n, j, j) = 1.f;
          ImKH(n, j, 3) -= K(n, j, 0);
          ImKH(n, j, 4) -= K(n, j, 1);
        }
      }
      MPlex5S<N> psErrLoc_upd;
      if (!joseph) {
        PsErrLocUpd(ImKH, psErrLoc, psErrLoc_upd);
      } else {
        // final_fit update_joseph: C' = (I - K H) C (I - K H)^T + K V K^T, V the hit's local covariance (msErr_loc,
        // after the CPE), H picking the local position (parameters 3 and 4); the gain K and the parameters as above
        MPLEX_SIMD
        for (int n = 0; n < N; ++n) {
          float gainV[5][2], fwdTerm[5][5];
          for (int i = 0; i < 5; ++i) {
            gainV[i][0] = K(n, i, 0) * msErr_loc(n, 0, 0) + K(n, i, 1) * msErr_loc(n, 0, 1);
            gainV[i][1] = K(n, i, 0) * msErr_loc(n, 0, 1) + K(n, i, 1) * msErr_loc(n, 1, 1);
          }
          for (int j = 0; j < 5; ++j)
            for (int i = 0; i < 5; ++i)
              fwdTerm[i][j] = psErrLoc(n, i, j) - K(n, i, 0) * psErrLoc(n, 3, j) - K(n, i, 1) * psErrLoc(n, 4, j);
          for (int i = 0; i < 5; ++i)
            for (int j = 0; j <= i; ++j)
              psErrLoc_upd(n, i, j) = fwdTerm[i][j] - fwdTerm[i][3] * K(n, j, 0) - fwdTerm[i][4] * K(n, j, 1) +
                                      gainV[i][0] * K(n, j, 0) + gainV[i][1] * K(n, j, 1);
        }
      }
      if (localStates) {
        if constexpr (kPredOut) {
          if (localStates->predPar)
            *localStates->predPar = lp;
          if (localStates->predErr)
            *localStates->predErr = psErrLoc;
        }
        if (localStates->updPar)
          *localStates->updPar = lp_upd;
        if (localStates->updErr)
          *localStates->updErr = psErrLoc_upd;
        if (localStates->pzSign)
          *localStates->pzSign = pzSign;
      }

      //convert local updated parameters into CCS
      MPlexHV<N> lxu;
      MPlexHV<N> lpu;
      MPLEX_SIMD
      for (int n = 0; n < N; ++n) {
        lxu(n, 0, 0) = lp_upd(n, 3, 0);
        lxu(n, 1, 0) = lp_upd(n, 4, 0);
        lxu(n, 2, 0) = 0.f;
        lpu(n, 2, 0) =
            pzSign(n, 0, 0) / (std::max(std::abs(lp_upd(n, 0, 0)), 1.e-9f) *
                               std::sqrt(1.f + lp_upd(n, 1, 0) * lp_upd(n, 1, 0) + lp_upd(n, 2, 0) * lp_upd(n, 2, 0)));
        lpu(n, 0, 0) = lpu(n, 2, 0) * lp_upd(n, 1, 0);
        lpu(n, 1, 0) = lpu(n, 2, 0) * lp_upd(n, 2, 0);
      }
      MPlexHV<N> gxu;
      RotateVectorOnPlaneTransp(rot, lxu, gxu);
      MPLEX_SIMD
      for (int n = 0; n < N; ++n) {
        gxu(n, 0, 0) += plPnt(n, 0, 0);
        gxu(n, 1, 0) += plPnt(n, 1, 0);
        gxu(n, 2, 0) += plPnt(n, 2, 0);
      }
      MPlexHV<N> gpu;
      RotateVectorOnPlaneTransp(rot, lpu, gpu);

      MPlexQF<N> p;
      MPLEX_SIMD
      for (int n = 0; n < N; ++n) {
        pt(n, 0, 0) = std::sqrt(gpu.At(n, 0, 0) * gpu.At(n, 0, 0) + gpu.At(n, 1, 0) * gpu.At(n, 1, 0));
        p(n, 0, 0) = std::sqrt(pt.At(n, 0, 0) * pt.At(n, 0, 0) + gpu.At(n, 2, 0) * gpu.At(n, 2, 0));
        sinP(n, 0, 0) = gpu.At(n, 1, 0) / pt(n, 0, 0);
        cosP(n, 0, 0) = gpu.At(n, 0, 0) / pt(n, 0, 0);
        sinT(n, 0, 0) = pt(n, 0, 0) / p(n, 0, 0);
        cosT(n, 0, 0) = gpu.At(n, 2, 0) / p(n, 0, 0);
      }

      MPLEX_SIMD
      for (int n = 0; n < N; ++n) {
        outPar(n, 0, 0) = gxu.At(n, 0, 0);
        outPar(n, 1, 0) = gxu.At(n, 1, 0);
        outPar(n, 2, 0) = gxu.At(n, 2, 0);
        outPar(n, 3, 0) = 1.f / pt(n, 0, 0);
        outPar(n, 4, 0) = getPhi(gpu.At(n, 0, 0), gpu.At(n, 1, 0));
        outPar(n, 5, 0) = getTheta(pt(n, 0, 0), gpu.At(n, 2, 0));
      }

      MPlex65<N> jacCurv2CCS(0.f);
      MPLEX_SIMD
      for (int n = 0; n < N; ++n) {
        jacCurv2CCS(n, 0, 3) = -sinP(n, 0, 0);
        jacCurv2CCS(n, 0, 4) = -cosT(n, 0, 0) * cosP(n, 0, 0);
        jacCurv2CCS(n, 1, 3) = cosP(n, 0, 0);
        jacCurv2CCS(n, 1, 4) = -cosT(n, 0, 0) * sinP(n, 0, 0);
        jacCurv2CCS(n, 2, 4) = sinT(n, 0, 0);
        jacCurv2CCS(n, 3, 0) = inChg(n, 0, 0) / sinT(n, 0, 0);
        jacCurv2CCS(n, 3, 1) = outPar(n, 3, 0) * cosT(n, 0, 0) / sinT(n, 0, 0);
        jacCurv2CCS(n, 4, 2) = 1.f;
        jacCurv2CCS(n, 5, 1) = -1.f;
        if (std::signbit(lp_upd(n, 0, 0)) != std::signbit(lp(n, 0, 0))) {
          outPar(n, 3, 0) = -outPar(n, 3, 0);
          jacCurv2CCS(n, 3, 0) = -jacCurv2CCS(n, 3, 0);
        }
      }

      MPlexHV<N> tnl;
      MPLEX_SIMD
      for (int n = 0; n < N; ++n) {
        const float abslpupd00 = std::max(std::abs(lp_upd(n, 0, 0)), 1.e-9f);
        tnl(n, 0, 0) = lpu(n, 0, 0) * abslpupd00;
        tnl(n, 1, 0) = lpu(n, 1, 0) * abslpupd00;
        tnl(n, 2, 0) = lpu(n, 2, 0) * abslpupd00;
      }
      MPlexHV<N> tn;
      RotateVectorOnPlaneTransp(rot, tnl, tn);
      MPLEX_SIMD
      for (int n = 0; n < N; ++n) {
        vn(n, 2, 0) = std::max(1.e-30f, std::sqrt(tn(n, 0, 0) * tn(n, 0, 0) + tn(n, 1, 0) * tn(n, 1, 0)));
        un(n, 0, 0) = -tn(n, 1, 0) / vn(n, 2, 0);
        un(n, 1, 0) = tn(n, 0, 0) / vn(n, 2, 0);
        un(n, 2, 0) = 0.f;
        vn(n, 0, 0) = -tn(n, 2, 0) * un(n, 1, 0);
        vn(n, 1, 0) = tn(n, 2, 0) * un(n, 0, 0);
      }
      MPlex55<N> jacLoc2Curv(0.f);
      MPLEX_SIMD
      for (int n = 0; n < N; ++n) {
        const float bF = use_param_b_field
                             ? 0.01f * Const::sol *
                                   Config::bFieldFromZR(bField, psPar(n, 2, 0), hipo(psPar(n, 0, 0), psPar(n, 1, 0)))
                             : 0.01f * Const::sol * Config::Bfield;
        const float qh2 = bF * lp_upd(n, 0, 0);
        const float cosl1 = 1.f / vn(n, 2, 0);
        const float uj = un(n, 0, 0) * rot(n, 0, 0) + un(n, 1, 0) * rot(n, 0, 1);
        const float uk = un(n, 0, 0) * rot(n, 1, 0) + un(n, 1, 0) * rot(n, 1, 1);
        const float vj = vn(n, 0, 0) * rot(n, 0, 0) + vn(n, 1, 0) * rot(n, 0, 1) + vn(n, 2, 0) * rot(n, 0, 2);
        const float vk = vn(n, 0, 0) * rot(n, 1, 0) + vn(n, 1, 0) * rot(n, 1, 1) + vn(n, 2, 0) * rot(n, 1, 2);
        const float cosz = vn(n, 2, 0) * qh2;
        jacLoc2Curv(n, 0, 0) = 1.f;
        jacLoc2Curv(n, 1, 1) = tnl(n, 2, 0) * vj;
        jacLoc2Curv(n, 1, 2) = tnl(n, 2, 0) * vk;
        jacLoc2Curv(n, 2, 1) = tnl(n, 2, 0) * uj * cosl1;
        jacLoc2Curv(n, 2, 2) = tnl(n, 2, 0) * uk * cosl1;
        jacLoc2Curv(n, 3, 3) = uj;
        jacLoc2Curv(n, 3, 4) = uk;
        jacLoc2Curv(n, 4, 3) = vj;
        jacLoc2Curv(n, 4, 4) = vk;
        jacLoc2Curv(n, 2, 3) = tnl(n, 0, 0) * (cosz * cosl1);
        jacLoc2Curv(n, 2, 4) = tnl(n, 1, 0) * (cosz * cosl1);
      }

      MPlex65<N> jacLoc2CCS;
      JacLoc2CCS(jacCurv2CCS, jacLoc2Curv, jacLoc2CCS);

      MPlex65<N> temp65;
      OutErrCCS(jacLoc2CCS, psErrLoc_upd, temp65);
      OutErrCCSTransp(temp65, jacLoc2CCS, outErr);
    }
  }

  //============================================================================
  // Kalman operations - Plane wrappers (KalmanUtilsMPlex.cc)
  //============================================================================

  template <idx_t N>
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void kalmanPropagateAndUpdatePlane(const MPlexLS<N>& psErr,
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
                                                                         const int N_proc,
                                                                         const PropagationFlags& propFlags,
                                                                         const bool propToHit) {
    MPlexQF<N> dummy_chi2;
    if (propToHit) {
      MPlexLS<N> propErr;
      MPlexLV<N> propPar;
      propagateHelixToPlaneMPlex(psErr, psPar, Chg, plPnt, plNrm, propErr, propPar, outFailFlag, N_proc, propFlags);

      kalmanOperationPlaneLocal(KFO_Update_Params | KFO_Local_Cov,
                                propErr,
                                propPar,
                                Chg,
                                msErr,
                                msPar,
                                plNrm,
                                plDir,
                                plPnt,
                                outErr,
                                outPar,
                                dummy_chi2,
                                N_proc);
    } else {
      kalmanOperationPlaneLocal(KFO_Update_Params | KFO_Local_Cov,
                                psErr,
                                psPar,
                                Chg,
                                msErr,
                                msPar,
                                plNrm,
                                plDir,
                                plPnt,
                                outErr,
                                outPar,
                                dummy_chi2,
                                N_proc);
    }

    kalmanCheckChargeFlip(outPar, Chg, N_proc);
  }

  template <idx_t N>
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void kalmanPropagateAndComputeChi2Plane(const MPlexLS<N>& psErr,
                                                                              const MPlexLV<N>& psPar,
                                                                              const MPlexQI<N>& inChg,
                                                                              const MPlexHS<N>& msErr,
                                                                              const MPlexHV<N>& msPar,
                                                                              const MPlexHV<N>& plNrm,
                                                                              const MPlexHV<N>& plDir,
                                                                              const MPlexHV<N>& plPnt,
                                                                              MPlexQF<N>& outChi2,
                                                                              MPlexLV<N>& propPar,
                                                                              MPlexQI<N>& outFailFlag,
                                                                              const int N_proc,
                                                                              const PropagationFlags& propFlags,
                                                                              const bool propToHit) {
    MPlexLS<N> dummy_err;
    MPlexLV<N> dummy_par;
    propPar = psPar;
    if (propToHit) {
      MPlexLS<N> propErr;
      propagateHelixToPlaneMPlex(psErr, psPar, inChg, plPnt, plNrm, propErr, propPar, outFailFlag, N_proc, propFlags);

      kalmanOperationPlaneLocal(KFO_Calculate_Chi2,
                                propErr,
                                propPar,
                                inChg,
                                msErr,
                                msPar,
                                plNrm,
                                plDir,
                                plPnt,
                                dummy_err,
                                dummy_par,
                                outChi2,
                                N_proc);
    } else {
      kalmanOperationPlaneLocal(KFO_Calculate_Chi2,
                                psErr,
                                psPar,
                                inChg,
                                msErr,
                                msPar,
                                plNrm,
                                plDir,
                                plPnt,
                                dummy_err,
                                dummy_par,
                                outChi2,
                                N_proc);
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
          propagateHelixToPlaneSubStepMPlex(psErr,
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
      MPLEX_SIMD
      for (int n = 0; n < N; ++n) {
        if (outPar.At(n, 3, 0) < 0) {
          Chg.At(n, 0, 0) = -Chg.At(n, 0, 0);
          outPar.At(n, 3, 0) = -outPar.At(n, 3, 0);
        }
      }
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
