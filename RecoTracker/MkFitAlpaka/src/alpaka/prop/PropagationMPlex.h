#ifndef RecoTracker_MkFitAlpaka_src_alpaka_prop_PropagationMPlex_h
#define RecoTracker_MkFitAlpaka_src_alpaka_prop_PropagationMPlex_h

// Portable transliteration of the MkFitCore propagation formulas behind the plane steps (PlaneSteps.h), same operations
// in the same order; field and material come from PropagationFlags.

#include <algorithm>
#include <cmath>

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "RecoTracker/MkFitAlpaka/interface/math/Config.h"
#include "RecoTracker/MkFitAlpaka/interface/math/MathUtils.h"
#include "RecoTracker/MkFitAlpaka/interface/math/vdtMath.h"
#include "RecoTracker/MkFitAlpaka/interface/matriplex/MatriplexBackend.h"
#include "RecoTracker/MkFitAlpaka/interface/matriplex/MatriplexCommon.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/prop/PropagationFlags.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev {

  // the names of the propagation code (and of its callers) that are not in MatriplexBackend.h
  using idx_t = ::mkfitdev::Matriplex::idx_t;
  using ::mkfitdev::isFinite;
  using ::mkfitdev::prop::Material;
  using ::mkfitdev::prop::material_checked;
  using ::mkfitdev::prop::PropagationFlags;

  //============================================================================
  // PropagationMPlex.h inlines
  //============================================================================

  template <idx_t N>
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void squashPhiMPlex(MPlexLV<N>& par, const int N_proc) {
    MPLEX_SIMD
    for (int n = 0; n < N; ++n) {
      if (n < N_proc) {
        if (par(n, 4, 0) >= Const::PI)
          par(n, 4, 0) -= Const::TwoPI;
        if (par(n, 4, 0) < -Const::PI)
          par(n, 4, 0) += Const::TwoPI;
      }
    }
  }

  //============================================================================
  // Generated multiplications (the .ah files are the MkFitCore scalar branches)
  //============================================================================

  namespace propdetail {

    template <idx_t N>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void MultHelixPlaneProp(const MPlexLL<N>& A,
                                                                const MPlexLS<N>& B,
                                                                MPlexLL<N>& C) {
      typedef float T;
      const T* a = A.fArray;
      const T* b = B.fArray;
      T* c = C.fArray;
#include "MultHelixPlaneProp.ah"
    }

    template <idx_t N>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void MultHelixPlanePropTransp(const MPlexLL<N>& A,
                                                                      const MPlexLL<N>& B,
                                                                      MPlexLS<N>& C) {
      typedef float T;
      const T* a = A.fArray;
      const T* b = B.fArray;
      T* c = C.fArray;
#include "MultHelixPlanePropTransp.ah"
    }

    template <idx_t N>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void JacErrPropCurv1(const MPlex65<N>& A, const MPlex55<N>& B, MPlex65<N>& C) {
      typedef float T;
      const T* a = A.fArray;
      const T* b = B.fArray;
      T* c = C.fArray;
#include "JacErrPropCurv1.ah"
    }

    template <idx_t N>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void JacErrPropCurv2(const MPlex65<N>& A, const MPlex56<N>& B, MPlexLL<N>& C) {
      typedef float T;
      const T* a = A.fArray;
      const T* b = B.fArray;
      T* c = C.fArray;
#include "JacErrPropCurv2.ah"
    }

  }  // namespace propdetail

  //============================================================================
  // PropagationMPlexCommon.cc
  //============================================================================

  template <idx_t N>
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void applyMaterialEffects(const MPlexQF<N>& hitsRl,
                                                                const MPlexQF<N>& hitsXi,
                                                                const MPlexQF<N>& propSign,
                                                                const MPlexHV<N>& plNrm,
                                                                MPlexLS<N>& outErr,
                                                                MPlexLV<N>& outPar,
                                                                const int N_proc,
                                                                const MPlexQF<N>* msRefP = nullptr) {
    // sin and cos of theta and phi for every slot ahead of the slot loop, as MkFitCore (Matriplex::fast_sincos)
    float sin_theta[N], cos_theta[N], sin_phi[N], cos_phi[N];
    MPLEX_SIMD
    for (int n = 0; n < N; ++n)
      vdt::fast_sincosf(outPar.constAt(n, 5, 0), sin_theta[n], cos_theta[n]);
    MPLEX_SIMD
    for (int n = 0; n < N; ++n)
      vdt::fast_sincosf(outPar.constAt(n, 4, 0), sin_phi[n], cos_phi[n]);
    MPLEX_SIMD
    for (int n = 0; n < N; ++n) {
      if (n >= N_proc)
        continue;
      float radL = hitsRl.constAt(n, 0, 0);
      if (radL < 1e-13f)
        continue;  //ugly, please fixme
      const float ipt = outPar.constAt(n, 3, 0);
      const float pt = 1.f / ipt;  //fixme, make sure it is positive?
      const float ipt2 = ipt * ipt;
      const float sT = sin_theta[n];
      const float cT = cos_theta[n];
      const float p = pt / sT;
      const float pz = p * cT;
      const float p2 = p * p;
      constexpr float mpi = 0.140;       // m=140 MeV, pion
      constexpr float mpi2 = mpi * mpi;  // m=140 MeV, pion
      const float beta2 = p2 / (p2 + mpi2);
      const float beta = std::sqrt(beta2);
      //radiation lenght, corrected for the crossing angle (cos alpha from dot product of radius vector and momentum)
      const float sinP = sin_phi[n];
      const float cosP = cos_phi[n];
      const float invCos = p / std::abs(pt * cosP * plNrm.constAt(n, 0, 0) + pt * sinP * plNrm.constAt(n, 1, 0) +
                                        pz * plNrm.constAt(n, 2, 0));
      radL = radL * invCos;  // general: invCos is p/|p.n| with n the module normal
      if (radL < 1e-13f)
        continue;
      // msRefP (final_fit::Pass::ms_ref_p): theta0 at a fixed reference momentum instead of the
      // running estimate; only theta0 changes
      const float pMS = msRefP ? msRefP->constAt(n, 0, 0) : p;
      const float betaMS = msRefP ? std::sqrt(pMS * pMS / (pMS * pMS + mpi2)) : beta;
      const float thetaMSC = 0.0136f * (1.f + 0.038f * vdt::fast_logf(radL)) / (betaMS * pMS);  // eq 32.15
      const float thetaMSC2 = thetaMSC * thetaMSC * radL;
      if constexpr (Config::usePtMultScat) {
        outErr.At(n, 3, 3) += thetaMSC2 * pz * pz * ipt2 * ipt2;
        outErr.At(n, 3, 5) -= thetaMSC2 * pz * ipt2;
        outErr.At(n, 4, 4) += thetaMSC2 * p2 * ipt2;
        outErr.At(n, 5, 5) += thetaMSC2;
      } else {
        outErr.At(n, 4, 4) += thetaMSC2;
        outErr.At(n, 5, 5) += thetaMSC2;
      }
      // energy loss
      const float gamma2 = (p2 + mpi2) / mpi2;
      const float gamma = std::sqrt(gamma2);  //1.f/std::sqrt(1.f - std::min(beta2, 0.999999f));
      constexpr float me = 0.0005;            // m=0.5 MeV, electron
      const float wmax = 2.f * me * beta2 * gamma2 / (1.f + 2.f * gamma * me / mpi + me * me / (mpi * mpi));
      constexpr float I = 16.0e-9 * 10.75;
      const float deltahalf = vdt::fast_logf(28.816e-9f * std::sqrt(2.33f * 0.498f) / I) - 0.5f;
      const float dEdx = beta < 1.f
                             ? (2.f * (hitsXi.constAt(n, 0, 0) * invCos *
                                       (0.5f * vdt::fast_logf(2.f * me * wmax / (I * I)) - beta2 - deltahalf) / beta2))
                             : 0.f;  //protect against infs and nans
      const float dP = propSign.constAt(n, 0, 0) * dEdx / beta;
      outPar.At(n, 3, 0) = p / (std::max(p - dP, 0.001f) * pt);  //stay above 1MeV
      // Bethe-Bloch straggling variance, the CMS EnergyLossUpdator form (the double literal 0.5 is MkFitCore's)
      const float dEdx2 = (hitsXi.constAt(n, 0, 0) * invCos / beta2) * wmax * (1 - beta2 * 0.5);
      outErr.At(n, 3, 3) += dEdx2 / (beta2 * p2 * pt * pt);
    }
  }

  //============================================================================
  // PropagationMPlexPlane.cc, FinalFit.cc : formulas of the plane steps
  //============================================================================

  namespace propdetail {

    // getBFieldFromZXY for one slot: the field at the start of a step (plane::field_at_start) or at its chord midpoint
    // (final_fit field_at_mid), with the ES constants of the building or, with use_fit_b_field, of the final fit
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE float bFieldFromZXY(const PropagationFlags& pf, float z, float x, float y) {
      return Config::bFieldFromZR(pf.startField(), z, hipo(x, y));
    }

    // errPropFromPathL_impl (plane::jacobian): the Jacobian of a step, outPar and the start trig given
    template <idx_t N>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void errPropFromPathL_impl(const MPlexLV<N>& __restrict__ inPar,
                                                                   const MPlexQI<N>& __restrict__ inChg,
                                                                   const MPlexQF<N>& sinPinV,
                                                                   const MPlexQF<N>& cosPinV,
                                                                   const MPlexQF<N>& sinTV,
                                                                   const MPlexQF<N>& cosTV,
                                                                   const MPlexLV<N>& __restrict__ outPar,
                                                                   const MPlexQF<N>& __restrict__ bFld,
                                                                   const MPlexQF<N>& __restrict__ s,
                                                                   MPlexLL<N>& __restrict__ errorProp,
                                                                   const int N_proc) {
      MPlex55<N> errorPropCurv(0.0f);
      MPlex56<N> jacCCS2Curv(0.0f);
      MPlex65<N> jacCurv2CCS(0.0f);

      MPLEX_SIMD
      for (int n = 0; n < N; ++n) {
        const float sinPin = sinPinV[n];
        const float cosPin = cosPinV[n];
        float sinPout, cosPout;
        vdt::fast_sincosf(outPar(n, 4, 0), sinPout, cosPout);
        const float sinT = sinTV[n];
        const float cosT = cosTV[n];

        // use code from AnalyticalCurvilinearJacobian::computeFullJacobian for error propagation in curvilinear coordinates, then convert to CCS
        const float qbp = inChg(n, 0, 0) < 0 ? -(sinT * inPar(n, 3, 0)) : (sinT * inPar(n, 3, 0));
        // calculate transport matrix
        // Origin: TRPRFN
        const float t11 = cosPin * sinT;
        const float t12 = sinPin * sinT;
        const float t21 = cosPout * sinT;
        const float t22 = sinPout * sinT;
        const float cosl1 = 1.f / sinT;
        const float bF = Const::sol_over_100 * bFld[n];
        const float q = -bF * qbp;
        const float theta = q * s[n];
        // from the half angle: 1 - cos and theta - sin without cancellation at small turning angle
        float sinth, costh;
        vdt::fast_sincosf(0.5f * theta, sinth, costh);
        const float sint = 2.f * sinth * costh;
        const float omcost = 2.f * sinth * sinth;
        const float cost = 1.f - omcost;
        // theta - sin(theta): below theta = 1 from its series to theta^9, above it the difference
        const float t2 = theta * theta;
        const float tmsint = std::abs(theta) < 1.f
                                 ? theta * t2 / 6.f * (1.f - t2 / 20.f * (1.f - t2 / 42.f * (1.f - t2 / 72.f)))
                                 : theta - sint;
        const float dx1 = inPar(n, 0, 0) - outPar(n, 0, 0);
        const float dx2 = inPar(n, 1, 0) - outPar(n, 1, 0);
        const float dx3 = inPar(n, 2, 0) - outPar(n, 2, 0);
        const float u11 = -sinPin;
        const float u12 = cosPin;
        const float v11 = -cosT * u12;
        const float v12 = cosT * u11;
        const float v13 = sinT;
        const float u21 = -sinPout;
        const float u22 = cosPout;
        const float v21 = -cosT * u22;
        const float v22 = cosT * u21;
        const float v23 = sinT;
        // now prepare the transport matrix

        //   1/p - doesn't change since |p1| = |p2|
        errorPropCurv(n, 0, 0) = 1.f;
        for (int i = 1; i < 5; ++i)
          errorPropCurv(n, 0, i) = 0.f;
        //   lambda
        errorPropCurv(n, 1, 0) = 0.f;
        errorPropCurv(n, 1, 1) =
            cost * (v11 * v21 + v12 * v22 + v13 * v23) + sint * (-v12 * v21 + v11 * v22) + omcost * v13 * v23;
        errorPropCurv(n, 1, 2) = (cost * (u11 * v21 + u12 * v22) + sint * (-u12 * v21 + u11 * v22)) * sinT;
        errorPropCurv(n, 1, 3) = 0.f;
        errorPropCurv(n, 1, 4) = 0.f;
        //   phi
        errorPropCurv(n, 2, 0) = bF * v23 * (t21 * dx1 + t22 * dx2 + cosT * dx3) * cosl1;
        errorPropCurv(n, 2, 1) = (cost * (v11 * u21 + v12 * u22) + sint * (-v12 * u21 + v11 * u22) +
                                  v23 * (-sint * (v11 * t21 + v12 * t22 + v13 * cosT) +
                                         omcost * (-v11 * t22 + v12 * t21) - tmsint * cosT * v13)) *
                                 cosl1;
        errorPropCurv(n, 2, 2) = (cost * (u11 * u21 + u12 * u22) + sint * (-u12 * u21 + u11 * u22) +
                                  v23 * (-sint * (u11 * t21 + u12 * t22) + omcost * (-u11 * t22 + u12 * t21))) *
                                 cosl1 * sinT;
        errorPropCurv(n, 2, 3) = -q * v23 * (u11 * t21 + u12 * t22) * cosl1;
        errorPropCurv(n, 2, 4) = -q * v23 * (v11 * t21 + v12 * t22 + v13 * cosT) * cosl1;

        //   yt
        if (n < N_proc) {
          const float cutCriterion = std::abs(s[n] * sinT * inPar(n, 3, 0));
          const float limit = 5.f;  // valid for propagations with effectively float precision
          if (cutCriterion > limit) {
            const float pp = 1.f / qbp;
            errorPropCurv(n, 3, 0) = pp * (u21 * dx1 + u22 * dx2);
            errorPropCurv(n, 4, 0) = pp * (v21 * dx1 + v22 * dx2 + v23 * dx3);
          } else {
            const float temp1 = -t12 * u21 + t11 * u22;
            const float s2 = s[n] * s[n];
            const float secondOrder41 = -0.5f * bF * temp1 * s2;
            const float temp2 = -t11 * u21 - t12 * u22;
            const float s3 = s2 * s[n];
            const float s4 = s3 * s[n];
            const float h2 = bF * bF;
            const float h3 = h2 * bF;
            const float qbp2 = qbp * qbp;
            const float thirdOrder41 = 1.f / 3 * h2 * s3 * qbp * temp2;
            const float fourthOrder41 = 1.f / 8 * h3 * s4 * qbp2 * temp1;
            errorPropCurv(n, 3, 0) = secondOrder41 + (thirdOrder41 + fourthOrder41);
            const float temp3 = -t12 * v21 + t11 * v22;
            const float secondOrder51 = -0.5f * bF * temp3 * s2;
            const float temp4 = -t11 * v21 - t12 * v22;
            const float thirdOrder51 = 1.f / 3 * h2 * s3 * qbp * temp4;
            const float fourthOrder51 = 1.f / 8 * h3 * s4 * qbp2 * temp3;
            errorPropCurv(n, 4, 0) = secondOrder51 + (thirdOrder51 + fourthOrder51);
          }
        }

        errorPropCurv(n, 3, 1) = (sint * (v11 * u21 + v12 * u22) + omcost * (-v12 * u21 + v11 * u22)) / q;
        errorPropCurv(n, 3, 2) = (sint * (u11 * u21 + u12 * u22) + omcost * (-u12 * u21 + u11 * u22)) * sinT / q;
        errorPropCurv(n, 3, 3) = (u11 * u21 + u12 * u22);
        errorPropCurv(n, 3, 4) = (v11 * u21 + v12 * u22);
        //   zt
        errorPropCurv(n, 4, 1) =
            (sint * (v11 * v21 + v12 * v22 + v13 * v23) + omcost * (-v12 * v21 + v11 * v22) + tmsint * v23 * v13) / q;
        errorPropCurv(n, 4, 2) = (sint * (u11 * v21 + u12 * v22) + omcost * (-u12 * v21 + u11 * v22)) * sinT / q;
        errorPropCurv(n, 4, 3) = (u11 * v21 + u12 * v22);
        errorPropCurv(n, 4, 4) = (v11 * v21 + v12 * v22 + v13 * v23);

        //now we need jacobians to convert to/from curvilinear and CCS
        // code from TrackState::jacobianCCSToCurvilinear
        jacCCS2Curv(n, 0, 3) = inChg(n, 0, 0) < 0 ? -sinT : sinT;
        jacCCS2Curv(n, 0, 5) = inChg(n, 0, 0) < 0 ? -(cosT * inPar(n, 3, 0)) : (cosT * inPar(n, 3, 0));
        jacCCS2Curv(n, 1, 5) = -1.f;
        jacCCS2Curv(n, 2, 4) = 1.f;
        jacCCS2Curv(n, 3, 0) = -sinPin;
        jacCCS2Curv(n, 3, 1) = cosPin;
        jacCCS2Curv(n, 4, 0) = -cosPin * cosT;
        jacCCS2Curv(n, 4, 1) = -sinPin * cosT;
        jacCCS2Curv(n, 4, 2) = sinT;

        // code from TrackState::jacobianCurvilinearToCCS
        jacCurv2CCS(n, 0, 3) = -sinPout;
        jacCurv2CCS(n, 0, 4) = -cosT * cosPout;
        jacCurv2CCS(n, 1, 3) = cosPout;
        jacCurv2CCS(n, 1, 4) = -cosT * sinPout;
        jacCurv2CCS(n, 2, 4) = sinT;
        jacCurv2CCS(n, 3, 0) = inChg(n, 0, 0) < 0 ? -(1.f / sinT) : (1.f / sinT);
        jacCurv2CCS(n, 3, 1) = outPar(n, 3, 0) * cosT / sinT;
        jacCurv2CCS(n, 4, 2) = 1.f;
        jacCurv2CCS(n, 5, 1) = -1.f;
      }

      //need to compute errorProp = jacCurv2CCS*errorPropCurv*jacCCS2Curv
      MPlex65<N> tmp;
      JacErrPropCurv1(jacCurv2CCS, errorPropCurv, tmp);
      JacErrPropCurv2(tmp, jacCCS2Curv, errorProp);
    }

    // from P.Avery's notes (http://www.phys.ufl.edu/~avery/fitting/transport.pdf eq. 5)
    // the root closest to zero in the cancellation-free form (Citardauq), as MkFitCore
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE float getS(float delta0,
                                                   float delta1,
                                                   float delta2,
                                                   float eta0,
                                                   float eta1,
                                                   float eta2,
                                                   float sinP,
                                                   float cosP,
                                                   float sinT,
                                                   float cosT,
                                                   float ipt,
                                                   int q,
                                                   float kinv,
                                                   float* ambiguity = nullptr) {
      const float A = delta0 * eta0 + delta1 * eta1 + delta2 * eta2;
      const float p0[3] = {cosP * sinT, sinP * sinT, cosT};
      const float B = (p0[0] * eta0 + p0[1] * eta1 + p0[2] * eta2);
      const float rho = kinv * sinT * ipt;
      const float C = -(eta0 * p0[1] - eta1 * p0[0]) * rho * 0.5f;
      const float s1 = 2.f * A / (-B - std::copysign(std::sqrt(B * B - 4.f * A * C), B));
      // Negative when the two roots are of comparable size, see getSNearPlanePoint().
      if (ambiguity)
        *ambiguity = B * B - 50.f * std::abs(A * C);
      return s1;
    }

    // For a lane getS() marks as ambiguous: near the turning point of a low-pT track the two roots are of comparable
    // size and the small-root formula can take the crossing across the module, so take the one landing nearer the
    // plane point, the module centre.
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE float getSNearPlanePoint(float delta0,
                                                                 float delta1,
                                                                 float delta2,
                                                                 float eta0,
                                                                 float eta1,
                                                                 float eta2,
                                                                 float sinP,
                                                                 float cosP,
                                                                 float sinT,
                                                                 float cosT,
                                                                 float ipt,
                                                                 float kinv,
                                                                 float s1) {
      const float A = delta0 * eta0 + delta1 * eta1 + delta2 * eta2;
      const float p0[3] = {cosP * sinT, sinP * sinT, cosT};
      const float rho = kinv * sinT * ipt;
      const float C = -(eta0 * p0[1] - eta1 * p0[0]) * rho * 0.5f;
      const float s2 = A / (C * s1);  // s1 s2 = A / C
      // Landing point relative to the plane point: delta + s p0 + (rho / 2) s^2 (-p0y, p0x, 0).
      auto dist2 = [&](float s) {
        const float c = 0.5f * rho * s * s;
        const float x = delta0 + s * p0[0] - c * p0[1];
        const float y = delta1 + s * p0[1] + c * p0[0];
        const float z = delta2 + s * p0[2];
        return x * x + y * y + z * z;
      };
      return dist2(s2) < dist2(s1) ? s2 : s1;
    }

    // ---- Radial-field correction (radial_field_corr with use_fit_b_field; final_fit brDeltaRPphiV): D = d(r*p_phi)
    // over one step, from the analytic flux of Bz = Z(z) (a r^2 + 1).
    template <idx_t N>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE float brDeltaRPphi(const MPlexLV<N>& inPar,
                                                           const MPlexLV<N>& outPar,
                                                           const MPlexQI<N>& inChg,
                                                           const Config::BFieldParams& m,
                                                           const int n) {
      const float x0 = inPar.constAt(n, 0, 0), y0 = inPar.constAt(n, 1, 0), z0 = inPar.constAt(n, 2, 0);
      const float x1 = outPar.constAt(n, 0, 0), y1 = outPar.constAt(n, 1, 0), z1 = outPar.constAt(n, 2, 0);
      const float r0sq = x0 * x0 + y0 * y0;
      const float r1sq = x1 * x1 + y1 * y1;
      const float qk = inChg.constAt(n, 0, 0) < 0 ? -Const::sol_over_100 : Const::sol_over_100;
      const float Z0 = (m.b0 * z0 + m.b1) * z0 + m.c1;
      const float Z1 = (m.b0 * z1 + m.b1) * z1 + m.c1;
      const float dz = z0 - z1;
      const float dZ = dz * (m.b0 * (z0 + z1) + m.b1);
      const float zmid = 0.5f * (z0 + z1);
      const float xm = 0.5f * (x0 + x1), ym = 0.5f * (y0 + y1);
      const float rmid2 = xm * xm + ym * ym;
      const float Zmid = (m.b0 * zmid + m.b1) * zmid + m.c1;
      const float Zm = 0.5f * (Z0 + Z1);
      // (Zm - Bc) in factored form: Zm - Zmid = b0 dz^2 / 4
      const float ZmB = 0.25f * m.b0 * dz * dz - Zmid * m.a * rmid2;
      const float D = r0sq - r1sq;
      const float S = r0sq + r1sq;
      const float f0 = 0.25f * m.a * r0sq * r0sq + 0.5f * r0sq;
      const float f1 = 0.25f * m.a * r1sq * r1sq + 0.5f * r1sq;
      return qk * (D * (0.25f * Zm * m.a * S + 0.5f * ZmB) + 0.5f * dZ * (f0 + f1));
    }

    // applyDpPhiV for one slot: rotate p_phi by half_d / r, keeping p_r and |p|; failing guards leave it
    template <idx_t N>
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void applyDpPhi(MPlexLV<N>& par, const float half_d, const int n) {
      const float x = par.constAt(n, 0, 0), y = par.constAt(n, 1, 0);
      const float rsq = x * x + y * y;
      const float ipt = par.constAt(n, 3, 0);
      const float rsq_s = (rsq > 1.e-8f) ? rsq : 1.f;
      const float ipt_s = (std::abs(ipt) > 1.e-9f) ? ipt : 1.f;
      float sinP, cosP, sinT, cosT;
      vdt::fast_sincosf(par.constAt(n, 4, 0), sinP, cosP);
      vdt::fast_sincosf(par.constAt(n, 5, 0), sinT, cosT);
      const float sinT_s = (std::abs(sinT) > 1.e-9f) ? sinT : 1.f;
      const float pt0 = 1.f / ipt_s;
      const float pt = ipt_s < 0.f ? -pt0 : pt0;  // Matriplex::negate_if_ltz(1 / ipt_s, ipt_s) = 1/|ipt|
      const float px = pt * cosP, py = pt * sinP;
      const float ptot = pt / sinT_s;
      const float pz = ptot * cosT;
      const float r = std::sqrt(rsq_s);
      const float invr = 1.f / r;
      const float dpphi = half_d / r;
      const float pr = (x * px + y * py) * invr;
      const float pphi = (x * py - y * px) * invr + dpphi;
      const float pt_new = std::sqrt(pr * pr + pphi * pphi);
      const float a2 = ptot * ptot - pt_new * pt_new;
      const float a2_s = (a2 > 0.f) ? a2 : 1.f;
      const float newphi = vdt::fast_atan2f((y * pr + x * pphi) * invr, (x * pr - y * pphi) * invr);
      const float pzn = std::copysign(std::sqrt(a2_s), pz);
      const float newtheta = vdt::fast_atan2f(pt_new, pzn);
      const float newipt = 1.f / pt_new;
      if (!(rsq > 1.e-8f) || !(std::abs(ipt) > 1.e-9f) || !(std::abs(sinT) > 1.e-9f))
        return;
      if (!(a2 > 0.f) || !(pt_new > 1.e-9f))
        return;
      par.At(n, 3, 0) = newipt;
      par.At(n, 4, 0) = newphi;
      par.At(n, 5, 0) = newtheta;
    }

  }  // namespace propdetail

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev

#endif
