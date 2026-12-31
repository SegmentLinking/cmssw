#ifndef RecoTracker_MkSeederAlpaka_plugins_alpaka_MkSeederFitFeatureKernels_h
#define RecoTracker_MkSeederAlpaka_plugins_alpaka_MkSeederFitFeatureKernels_h

// The fit features of the seed classifier appended for the v5 model (MkSeederSeedFeaturesSoA.h kFwdPt ..
// kHitChi2MaxOT; MkSeederConfig clf_ext), per final seed: the forward state at the last hit; the perigee (the closest
// approach of the backward fit's state on the first hit's plane, as the pixel track's); the forward state carried back
// to the first hit's plane through the hits' planes with the backward pass's propagation and material but without the
// updates (F'), then the same closest approach, and its differences to the perigee; the fits' chi2 and the per-hit
// chi2 increments of a forward refit and of the backward pass. The forward and backward passes are those of the seed
// fits (MkSeederFitKernels.h: mkFit's plane propagation in the parametrised field at the start of each step), so F'
// and the perigee differ by the hits' pulls and the multiple scattering, not by a field model.

#include <cmath>
#include <cstdint>

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"

#include "MkSeederDeviceTypes.h"
#include "MkSeederFitKernels.h"
#include "MkSeederPcaKernels.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkseeder::fitfeature {

  namespace mkf = ::ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev;
  using fit::kLanes;
  using fit::Lanes;
  using mkf::idx_t;
  constexpr int kH = ::mkseeder::kMaxSeedHits;

  // the backward pass of up to N seeds from their forward state at the last hit (par0, err0, chg0; n[l] >= 2 hits, 0:
  // no seed) as fit::beamlines() (the error rescaled, an update with every hit from the last to the first), its chi2
  // increment per hit (bwdChi2[l][k]); and the forward state carried along the same planes with the same propagation
  // and material without the updates (F': predPar, predErr, predChg on the first hit's plane). ok: both finite
  template <idx_t N>
  ALPAKA_FN_HOST_ACC inline void backwardPasses(const FitInputs &F,
                                                const int16_t (*lay)[kH],
                                                const uint32_t (*dh)[kH],
                                                const int *n,
                                                const float (*par0)[6],
                                                const float (*err0)[21],
                                                const int *chg0,
                                                bool *ok,
                                                float (*bwdChi2)[kH],
                                                float (*predPar)[6],
                                                float (*predErr)[21],
                                                int *predChg) {
    int l0 = 0;
    while (l0 < N && n[l0] <= 0)
      ++l0;
    if (l0 == N)
      return;
    Lanes<N> s, p;
    int nMax = 0;
    bool bad[N];
    for (int l = 0; l < N; ++l) {
      const int ll = n[l] > 0 ? l : l0;
      float e[21];
      for (int i = 0; i < 21; ++i)
        e[i] = err0[ll][i] * F.parameters.beamlineErrorRescale;
      s.load(l, par0[ll], e, chg0[ll]);
      p.load(l, par0[ll], err0[ll], chg0[ll]);
      nMax = std::max(nMax, n[l]);
      bad[l] = false;
    }
    const fit::PropagationFlags pf = fit::propagationFlags(F, true);
    for (int st = 0; st < nMax; ++st) {
      bool on[N];
      int16_t ly[N];
      uint32_t h[N];
      for (int l = 0; l < N; ++l) {
        on[l] = st < n[l];
        const int ll = n[l] > 0 ? l : l0, k = on[l] ? n[l] - 1 - st : 0;
        ly[l] = lay[ll][k], h[l] = dh[ll][k];
      }
      mkf::MPlexQF<N> c2;
      fit::propagateAndUpdate<N>(F, pf, ly, h, on, s, c2);
      // F': the propagation alone onto the same planes
      mkf::MPlexHV<N> pnt, nrm, dir;
      fit::modulePlanes<N>(F, ly, h, pnt, nrm, dir);
      Lanes<N> out;
      out.chg = p.chg;
      mkf::MPlexQI<N> fail;
      mkf::propagateHelixToPlaneMPlex<N>(p.err, p.par, p.chg, pnt, nrm, out.err, out.par, fail, N, pf);
      for (int l = 0; l < N; ++l) {
        if (!on[l])
          continue;
        p.copySlot(l, out);
        bwdChi2[l][n[l] - 1 - st] = c2(l, 0, 0);
        bad[l] = bad[l] || !s.finite(l, Lanes<N>::kFinite) || !p.finite(l, Lanes<N>::kFinite);
      }
    }
    for (int l = 0; l < N; ++l) {
      if (n[l] <= 0)
        continue;
      ok[l] = !bad[l] && p.finite(l, Lanes<N>::kPositive);
      p.store(l, predPar[l], predErr[l], predChg[l]);
    }
  }

  // a state at the beam line as the classifier's track quantities (MkSeederPcaKernels.h stateFeatures: a reco::Track
  // of the curvilinear state), q/pt and its error from the curvilinear (q/p, lambda) block
  struct TrackQuantities {
    double pt, qpt, qptErr, cot, cotErr, eta, etaErr, phi, phiErr, dxy, dxyErr, dz, dzErr;
    int q;
  };
  template <typename TAcc>
  ALPAKA_FN_ACC inline TrackQuantities trackQuantities(const TAcc &acc,
                                                       const pca::FreeTrajectoryState &f,
                                                       const double *bs) {
    TrackQuantities t;
    const double vx = f.x.x, vy = f.x.y, vz = f.x.z;
    const double px = f.p.x, py = f.p.y, pz = f.p.z;
    const double pt2 = px * px + py * py, p2 = pt2 + pz * pz;
    const double pt = alpaka::math::sqrt(acc, pt2), p = alpaka::math::sqrt(acc, p2);
    t.q = f.charge;
    t.pt = pt;
    t.qpt = f.charge / pt;
    const double cosl = pt / p, sinl = pz / p, qp = f.charge / p;
    const double d0 = 1. / cosl, d1 = qp * sinl / (cosl * cosl);
    t.qptErr = alpaka::math::sqrt(
        acc, alpaka::math::max(acc, 0., d0 * d0 * f.C[0][0] + 2. * d0 * d1 * f.C[0][1] + d1 * d1 * f.C[1][1]));
    t.cot = pz / pt;
    const double lambdaErr = alpaka::math::sqrt(acc, alpaka::math::max(acc, 0., f.C[1][1]));
    t.cotErr = (1. + t.cot * t.cot) * lambdaErr;
    t.eta = alpaka::math::log(acc, t.cot + alpaka::math::sqrt(acc, t.cot * t.cot + 1.));
    t.etaErr = lambdaErr * p / pt;
    t.phi = alpaka::math::atan2(acc, py, px);
    t.phiErr = alpaka::math::sqrt(acc, alpaka::math::max(acc, 0., f.C[2][2]));
    t.dxy = (-(vx - bs[0]) * py + (vy - bs[1]) * px) / pt;
    t.dxyErr = alpaka::math::sqrt(acc, alpaka::math::max(acc, 0., f.C[3][3]));
    t.dz = (vz - bs[2]) - ((vx - bs[0]) * px + (vy - bs[1]) * py) * pz / pt2;
    t.dzErr = alpaka::math::sqrt(acc, alpaka::math::max(acc, 0., f.C[4][4])) * p / pt;
    return t;
  }

  // the fit features of the final seeds (kLanes per work item): the forward refit (per-hit chi2), the backward pass
  // and F' (backwardPasses), then per seed the closest approaches and the features
  class KernelComputeFitFeatures {
  public:
    template <typename TAcc>
    ALPAKA_FN_ACC void operator()(const TAcc &acc, FitInputs F, PcaInputs v) const {
      using namespace ::mkseeder::seedfeature;
      constexpr float kNone = ::mkseeder::kSeedFeatureNone;
      const uint32_t n = *v.count < v.cap ? *v.count : v.cap;
      for (uint32_t g : cms::alpakatools::uniform_elements(acc, fit::laneGroups(n))) {
        int16_t lay[kLanes][kH];
        uint32_t dh[kLanes][kH];
        int nh[kLanes];
        float par[kLanes][6], err[kLanes][21], chi2f[kLanes];
        int chg[kLanes];
        bool any = false;
        for (int l = 0; l < kLanes; ++l) {
          const uint32_t i = g * kLanes + l;
          nh[l] = 0;
          if (i >= n)
            continue;
          auto O = v.features.inputs(i);
          for (int k = kFwdPt; k <= kHitChi2MaxOT; ++k)
            O(k) = kNone;
          if (!v.seeds.isKept(i) || v.seeds.nHits(i) < 2)
            continue;
          nh[l] = loadSeedHits(v.seeds, i, lay[l], dh[l]);
          loadState(v.states, i, par[l], err[l], chg[l], chi2f[l]);
          any = true;
        }
        if (!any)
          continue;
        // the forward refit's per-hit chi2 (its state is not used: the seed's own is F)
        float hitF[kLanes][kH], hitB[kLanes][kH];
        for (int l = 0; l < kLanes; ++l)
          for (int k = 0; k < kH; ++k)
            hitF[l][k] = hitB[l][k] = -1.f;
        {
          bool ok[kLanes];
          float p1[kLanes][6], e1[kLanes][21], c1[kLanes];
          int q1[kLanes];
          fit::fitSeeds<kLanes, kH>(acc, F, lay, dh, nh, ok, p1, e1, q1, c1, hitF);
        }
        bool ok[kLanes];
        float pPar[kLanes][6], pErr[kLanes][21];
        int pChg[kLanes];
        for (int l = 0; l < kLanes; ++l)
          ok[l] = false;
        backwardPasses<kLanes>(F, lay, dh, nh, par, err, chg, ok, hitB, pPar, pErr, pChg);
        for (int l = 0; l < kLanes; ++l) {
          if (nh[l] == 0)
            continue;
          const uint32_t i = g * kLanes + l;
          auto O = v.features.inputs(i);
          const int m = nh[l];
          // the forward state at the last hit
          {
            const float ipt = alpaka::math::abs(acc, par[l][3]);
            if (ipt > 0.f) {
              O(kFwdPt) = 1.f / ipt;
              O(kFwdPtErrorRelative) =
                  alpaka::math::sqrt(acc, alpaka::math::max(acc, 0.f, err[l][fit::sidx(3, 3)])) / ipt;
            }
            O(kFwdThetaError) = alpaka::math::sqrt(acc, alpaka::math::max(acc, 0.f, err[l][fit::sidx(5, 5)]));
            O(kFwdPhiError) = alpaka::math::sqrt(acc, alpaka::math::max(acc, 0.f, err[l][fit::sidx(4, 4)]));
          }
          // the chi2: the backward pass's sum, the largest per-hit increments (forward: hits 3..; backward: the hits
          // before the last two)
          {
            float sumB = 0.f, mx = 0.f, mxOT = 0.f;
            bool valid = true;
            for (int k = 0; k < m; ++k) {
              valid = valid && hitB[l][k] >= 0.f;
              sumB += alpaka::math::max(acc, 0.f, hitB[l][k]);
              float c = 0.f;
              if (k >= 3)
                c = alpaka::math::max(acc, c, hitF[l][k]);
              if (k <= m - 3)
                c = alpaka::math::max(acc, c, hitB[l][k]);
              mx = alpaka::math::max(acc, mx, c);
              if (!F.layerGeometry[lay[l][k]].isPixel())
                mxOT = alpaka::math::max(acc, mxOT, c);
            }
            if (valid) {
              O(kBwdChi2) = sumB;
              O(kBwdMinusFwdChi2) = sumB - chi2f[l];
            }
            O(kHitChi2Max) = mx, O(kHitChi2MaxOT) = mxOT;
          }
          // the perigee: the stored backward state (the pixel track's) on the first hit's plane
          if (!v.states.hasBeamlineState(i) || !v.beamlineAtFirstHit)
            continue;
          float m0[9];
          modulePlane(v.planes, v.layerGeometry[lay[l][0]].firstModule() + v.hits.detIdInLayer(dh[l][0]), m0);
          float bPar[6], bErr[21];
          int bChg;
          {
            const auto st = v.states[i];
            for (int d = 0; d < 6; ++d)
              bPar[d] = st.beamlineParameters()(d);
            for (int d = 0; d < 21; ++d)
              bErr[d] = st.beamlineCovariance()(d);
            bChg = st.beamlineCharge();
          }
          pca::FreeTrajectoryState b0, b1;
          if (!pca::seedFreeState(acc, v, bPar, bErr, bChg, m0, b0) ||
              !pca::closestApproachToBeamline(b0, v.beamSpot, b1))
            continue;
          const TrackQuantities P = trackQuantities(acc, b1, v.beamSpot);
          O(kPerigeePt) = P.pt;
          O(kPerigeePtErrorRelative) = P.qptErr * P.pt;
          O(kPerigeeEtaError) = P.etaErr;
          O(kPerigeePhiError) = P.phiErr;
          O(kPerigeeDxy) = P.dxy;
          O(kPerigeeDxyError) = P.dxyErr;
          O(kPerigeeDz) = P.dz;
          O(kPerigeeDzError) = P.dzErr;
          // F' at the first hit's plane, then the same closest approach
          pca::FreeTrajectoryState f0, f1;
          if (!ok[l] || !pca::seedFreeState(acc, v, pPar[l], pErr[l], pChg[l], m0, f0) ||
              !pca::closestApproachToBeamline(f0, v.beamSpot, f1))
            continue;
          const TrackQuantities Fp = trackQuantities(acc, f1, v.beamSpot);
          auto pull = [&](double d, double e1, double e2) {
            const double s2 = e1 * e1 + e2 * e2;
            return s2 > 0. ? float(d / alpaka::math::sqrt(acc, s2)) : kNone;
          };
          const double q = P.q;
          const double dqpt = q * (Fp.qpt - P.qpt);
          O(kDiffQOverPtPull) = pull(dqpt, Fp.qptErr, P.qptErr);
          O(kDiffQOverPtXPt) = dqpt * P.pt;
          O(kDiffCotPull) = pull(Fp.cot - P.cot, Fp.cotErr, P.cotErr);
          O(kDiffEtaXPt) = (Fp.eta - P.eta) * P.pt;
          double dphi = Fp.phi - P.phi;
          if (dphi > M_PI)
            dphi -= 2. * M_PI;
          else if (dphi < -M_PI)
            dphi += 2. * M_PI;
          dphi *= q;
          O(kDiffPhiPull) = pull(dphi, Fp.phiErr, P.phiErr);
          O(kDiffPhiXPt) = dphi * P.pt;
          const double ddxy = q * (Fp.dxy - P.dxy);
          O(kDiffDxyPull) = pull(ddxy, Fp.dxyErr, P.dxyErr);
          O(kDiffDxyXPt) = ddxy * P.pt;
          const double ddz = Fp.dz - P.dz;
          O(kDiffDzPull) = pull(ddz, Fp.dzErr, P.dzErr);
          O(kDiffDzXPt) = ddz * P.pt;
        }
      }
    }
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkseeder::fitfeature

#endif
