#ifndef RecoTracker_MkFitAlpaka_src_alpaka_seeds_LstSeedKernels_h
#define RecoTracker_MkFitAlpaka_src_alpaka_seeds_LstSeedKernels_h

// The host seed creator on the device (fitHostLike): FastHelix through two hits and the region origin, the creator's
// initial errors, one forward Kalman pass with mkFit's plane propagation and material and KFUpdator's (Joseph form)
// update, the pixel hits refitted with the track angles (the final fit's device PixelCPEGeneric), the creator's
// rejections.

#include <cstdint>
#include <limits>

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESConfig.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESView.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/HitSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/math/Config.h"
#include "RecoTracker/MkFitAlpaka/interface/math/MathUtils.h"
#include "RecoTracker/MkFitAlpaka/interface/matriplex/MatriplexBackend.h"
#include "RecoTracker/MkFitAlpaka/interface/seeds/SeedSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/seeds/alpaka/LstSeedFit.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackSoA.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/RowBatches.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/fit/FitKernels.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/prop/KalmanUtilsMPlex.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/prop/PropagationMPlex.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::lstseeds {

  using ::mkfitdev::ESView;
  using ::mkfitdev::HitSoAConstView;
  using ::mkfitdev::SeedSoAView;
  using namespace ::mkfitdev::lstseeds;
  using namespace ::mkfitdev::prop;

  // KFUpdator on the propagated state: the plane-local Kalman update with its chi2, the hit refitted by `cpe` where it
  // gives a CPE (the creator's TTRHBuilderWithTrackAngle), the covariance in KFUpdator's Joseph form
  // (I - KH) C (I - KH)^T + K V K^T, then the charge flip of a negative 1/pT. The Joseph form matters here:
  // after the creator's uninformative prior, the plain C - KHC loses the small variances (and so the 1/pT precision of
  // high-pT seeds) in float.
  template <idx_t N, typename TCpe = NoCpe>
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void seedUpdate(const MPlexLS<N>& psErr,
                                                      const MPlexLV<N>& psPar,
                                                      MPlexQI<N>& chg,
                                                      const MPlexHS<N>& msErr,
                                                      const MPlexHV<N>& msPar,
                                                      const MPlexHV<N>& plNrm,
                                                      const MPlexHV<N>& plDir,
                                                      const MPlexHV<N>& plPnt,
                                                      MPlexLS<N>& outErr,
                                                      MPlexLV<N>& outPar,
                                                      MPlexQF<N>& outChi2,
                                                      const int nProc,
                                                      const PropagationFlags& pflags,
                                                      const TCpe& cpe = TCpe{}) {
    kalmanOperationPlaneLocal(KFO_Calculate_Chi2 | KFO_Update_Params | KFO_Local_Cov,
                              psErr,
                              psPar,
                              chg,
                              msErr,
                              msPar,
                              plNrm,
                              plDir,
                              plPnt,
                              outErr,
                              outPar,
                              outChi2,
                              nProc,
                              cpe,
                              pflags.use_param_b_field,
                              pflags.startField(),
                              static_cast<const LocalStatesOut<N>*>(nullptr),
                              true);
    for (int n = 0; n < N; ++n) {
      if (outPar.At(n, 3, 0) < 0) {
        chg.At(n, 0, 0) = -chg.At(n, 0, 0);
        outPar.At(n, 3, 0) = -outPar.At(n, 3, 0);
      }
    }
  }

  struct LstSeedHitRow {
    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE static uint32_t row(ESView const& es, uint32_t nPixel, int layer, int index) {
      return (es.layers[layer].is_pixel() ? 0u : nPixel) + static_cast<uint32_t>(index);
    }
  };

  // Outcome of the host-structure fit (fitHostLike).
  enum LstHostLikeStatus : int {
    kHLOk = ::mkfitdev::lstseeds::kPixOk,
    kHLRejDPhi = ::mkfitdev::lstseeds::kPixRejDPhi,
    kHLRejBackward = ::mkfitdev::lstseeds::kPixRejBackward,
    kHLRejInvalid = ::mkfitdev::lstseeds::kPixRejInvalid
  };

  // A seed to fit: its hits and the region of its creator, GlobalTrackingRegion() with the origin (0, 0, 0) for the LST
  // seeds, the proto track's vertex and pT for the pixel seeds.
  struct SeedFitInput {
    const ::mkfitdev::HitOnTrack* hot;
    double vx, vy;
    float ptMin;
  };

  // The outcome of a seed fit; on kHLOk the updated state at the last seed hit (mkFit CCS, err as in TrackSoA).
  struct SeedFitState {
    int status;
    int charge;
    float par[6];
    float err[21];
  };

  // initialKinematic + initialError of the host creator in slot `lane` of an N-wide state
  template <typename TAcc, idx_t N>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void hostLikeStart(TAcc const& acc,
                                                    ESView const& es,
                                                    HitSoAConstView hits,
                                                    uint32_t nPixel,
                                                    SeedFitInput const& seedIn,
                                                    LstSeedFitConfig const& cfg,
                                                    const bool safePrior,
                                                    MPlexLV<N>& parA,
                                                    MPlexLS<N>& errA,
                                                    MPlexQI<N>& chg,
                                                    const int lane) {
    // ---- initialKinematic: FastHelix(outer = hit 1, middle = hit 0, vertex = region origin), double as the host
    const auto* hot = seedIn.hot;
    const uint32_t r0 = LstSeedHitRow::row(es, nPixel, hot[0].layer, hot[0].index);
    const uint32_t r1 = LstSeedHitRow::row(es, nPixel, hot[1].layer, hot[1].index);
    const double mx = hits[r0].x(), my = hits[r0].y(), mz = hits[r0].z();  // middle
    const double ox = hits[r1].x(), oy = hits[r1].y(), oz = hits[r1].z();  // outer
    const double vx = seedIn.vx, vy = seedIn.vy;
    const double cm2GeV = 0.01 * 0.3 * cfg.tesla0;
    constexpr double kMaxPt = 10000.;
    const double maxRho = kMaxPt / cm2GeV;
    // FastCircle through (outer, middle, vertex): exact circle through three points (FastCircle's Riemann-sphere
    // construction is exact for three points; the direct form differs at rounding level)
    const double ax = mx - vx, ay = my - vy, bx = ox - vx, by = oy - vy;
    const double cr = ax * by - ay * bx;
    double x0 = 0., y0 = 0., rho = 0.;
    bool circle =
        alpaka::math::abs(acc, cr) > 1e-12 * (ax * ax + ay * ay) * (bx * bx + by * by) / (1. + ax * ax + ay * ay);
    if (circle) {
      const double a2 = ax * ax + ay * ay, b2 = bx * bx + by * by;
      x0 = vx + (by * a2 - ay * b2) / (2. * cr);
      y0 = vy + (ax * b2 - bx * a2) / (2. * cr);
      rho = alpaka::math::sqrt(acc, (x0 - vx) * (x0 - vx) + (y0 - vy) * (y0 - vy));
    }
    double px, py, pz, zv;
    int q = 1;
    bool helix = circle && rho < maxRho;
    double dcphi = 0.;
    if (helix) {
      dcphi = ((ox - x0) * (mx - x0) + (oy - y0) * (my - y0)) / (rho * rho);
      helix = alpaka::math::abs(acc, dcphi) < 1.;
    }
    if (helix) {  // FastHelix::helixStateAtVertex
      const double pt = cm2GeV * rho;
      px = -cm2GeV * (vy - y0);
      py = cm2GeV * (vx - x0);
      if (px * (mx - vx) + py * (my - vy) < 0.) {
        px = -px;
        py = -py;
      }
      const double dzdrphi = (oz - mz) / (rho * alpaka::math::acos(acc, dcphi));
      pz = pt * dzdrphi;
      if (x0 * py - y0 * px < 0)
        q = -q;
      zv = mz;
      double ds = ((vx - x0) * (mx - x0) + (vy - y0) * (my - y0)) / (rho * rho);
      if (alpaka::math::abs(acc, ds) < 1.) {
        ds = rho * alpaka::math::acos(acc, ds);
        zv -= ds * dzdrphi;
      } else {
        const double dmv2 = (mx - vx) * (mx - vx) + (my - vy) * (my - vy);
        const double dom2 = (ox - mx) * (ox - mx) + (oy - my) * (oy - my);
        zv -= alpaka::math::sqrt(acc, dmv2 / dom2) * (oz - mz);
      }
    } else {  // FastHelix::straightLineStateAtVertex (maximum pT along the vertex -> middle chord, positive charge)
      const double cl = alpaka::math::sqrt(acc, ax * ax + ay * ay);
      px = kMaxPt * ax / cl;
      py = kMaxPt * ay / cl;
      const double rm = alpaka::math::sqrt(acc, mx * mx + my * my), ro = alpaka::math::sqrt(acc, ox * ox + oy * oy);
      const double dzdr = (oz - mz) / (ro - rm);
      pz = kMaxPt * dzdr;
      zv = mz - rm * dzdr;
    }
    const double pt2 = px * px + py * py;
    const double ptv = alpaka::math::sqrt(acc, pt2);
    const double p = alpaka::math::sqrt(acc, pt2 + pz * pz);
    const float sinL = pz / p, cosL = ptv / p, sinF = py / ptv, cosF = px / ptv;
    const float ipt = 1. / ptv;
    parA.At(lane, 0, 0) = vx;
    parA.At(lane, 1, 0) = vy;
    parA.At(lane, 2, 0) = zv;
    parA.At(lane, 3, 0) = ipt;
    parA.At(lane, 4, 0) = alpaka::math::atan2(acc, py, px);
    parA.At(lane, 5, 0) = alpaka::math::atan2(acc, ptv, pz);
    chg.At(lane, 0, 0) = q;

    // ---- initialError: the diagonal curvilinear (q/p, lambda, phi, xT, yT) prior rotated to mkFit's CCS
    //      (x, y, z, 1/pT, phi, theta)
    const float sin2th = cosL * cosL;
    float c00 =
        alpaka::math::max(acc, sin2th / (seedIn.ptMin * seedIn.ptMin), cfg.hlMinOneOverPtErr * cfg.hlMinOneOverPtErr);
    float cL = 1.f, cF = 1.f;       // "no good reason. no bad reason...."
    const float cT = cfg.originR2;  // (OriginTransverseErrorMultiplier * originRBound)^2
    float cY = cfg.originZ2 * sin2th + cT * (1.f - sin2th);
    if (safePrior) {
      // retry after a float failure (the host computes in double): the uninformative parts of the prior capped so
      // that one update stays within float range; the informative transverse part is kept
      const float sq = (ipt + cfg.hlSafeInvPtFloor) * cosL;
      c00 = alpaka::math::min(acc, c00, sq * sq);
      cL = cfg.hlSafeAngVar;
      cF = cfg.hlSafeAngVar;
      cY = alpaka::math::min(acc, cY, cfg.hlSafeYTVar);
    }
    for (int i = 0; i < 6; ++i)
      for (int j = 0; j <= i; ++j)
        errA.At(lane, i, j) = 0.f;
    errA.At(lane, 0, 0) = sinF * sinF * cT + sinL * sinL * cosF * cosF * cY;
    errA.At(lane, 1, 0) = -sinF * cosF * cT + sinL * sinL * sinF * cosF * cY;
    errA.At(lane, 1, 1) = cosF * cosF * cT + sinL * sinL * sinF * sinF * cY;
    errA.At(lane, 2, 0) = -sinL * cosL * cosF * cY;
    errA.At(lane, 2, 1) = -sinL * cosL * sinF * cY;
    errA.At(lane, 2, 2) = cosL * cosL * cY;
    const float dIptdL = ipt * sinL / cosL;
    errA.At(lane, 3, 3) = c00 / (cosL * cosL) + dIptdL * dIptdL * cL;
    errA.At(lane, 4, 4) = cF;
    errA.At(lane, 5, 3) = -dIptdL * cL;
    errA.At(lane, 5, 5) = cL;
  }

  // propagation flags of the creator fit: the final fit's field model and constants, with B at the start of each step
  // and no radial-field kick (the host's AnalyticalPropagator)
  ALPAKA_FN_ACC ALPAKA_FN_INLINE PropagationFlags hostLikeFlags(ESView const& es) {
    PropagationFlags pf = ::ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::fit::refitKernelFlags(es);
    pf.final_fit = false;
    pf.b_field_at_mid = false;
    pf.radial_field_corr = false;
    if (es.config->refit.elossSignFromPass) {
      pf.eloss_by_pass = true;
      pf.eloss_outward = true;  // along the momentum: energy lost
    }
    return pf;
  }

  // SeedFromConsecutiveHitsCreator::makeSeed (initialKinematic + initialError + buildSeed) with mkFit's propagation and
  // material, for nBatch seeds with nh hits each, one per lane; the free lanes repeat the first seed. The pixel hits are
  // refitted by `cpe` for the angles of the propagated state (cpe.rows = nullptr: as they are).
  template <idx_t N, typename TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void fitHostLike(TAcc const& acc,
                                                  ESView const& es,
                                                  HitSoAConstView hits,
                                                  uint32_t nPixel,
                                                  const SeedFitInput (&seedsIn)[N],
                                                  const int nBatch,
                                                  const int nh,
                                                  LstSeedFitConfig const& cfg,
                                                  const bool safePrior,
                                                  SeedFitState (&out)[N],
                                                  SeedFitCpe const& cpe = SeedFitCpe{}) {
    MPlexLV<N> parA;
    MPlexLS<N> errA;
    MPlexQI<N> chg;
    bool active[N];
    for (int i = 0; i < N; ++i) {
      hostLikeStart(acc, es, hits, nPixel, seedsIn[i < nBatch ? i : 0], cfg, safePrior, parA, errA, chg, i);
      active[i] = true;
    }
    // ---- buildSeed: one forward pass, propagate (with material at the destination) + checkHit + update per hit
    const PropagationFlags pf = hostLikeFlags(es);
    PropagationFlags pfNoMat = pf;
    pfNoMat.apply_material = false;
    MPlexLS<N> errP, errQ;
    MPlexLV<N> parP, parQ;
    MPlexQI<N> failFlag, noMat(0);
    MPlexQF<N> outChi2, matRadl, matBbxi;
    MPlexHS<N> msErr;
    MPlexHV<N> msPar, norm, dir, pnt;
    const bool perModule = es.config->refit.materialPerModule;
    const MPlexQF<N>* matRadlPtr = perModule ? &matRadl : nullptr;
    const MPlexQF<N>* matBbxiPtr = perModule ? &matBbxi : nullptr;
    ::ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::fit::FitCpe<N> hitCpe{cpe.tables, cpe.rows, {}};
    auto stop = [&](int i, int status) {
      active[i] = false;
      out[i].status = status;
    };
    for (int h = 0; h < nh; ++h) {
      for (int i = 0; i < N; ++i) {
        const ::mkfitdev::HitOnTrack ht = seedsIn[i < nBatch ? i : 0].hot[h];
        const uint32_t r = LstSeedHitRow::row(es, nPixel, ht.layer, ht.index);
        msPar.At(i, 0, 0) = hits[r].x();
        msPar.At(i, 1, 0) = hits[r].y();
        msPar.At(i, 2, 0) = hits[r].z();
        msErr.At(i, 0, 0) = hits[r].e00();
        msErr.At(i, 1, 0) = hits[r].e10();
        msErr.At(i, 1, 1) = hits[r].e11();
        msErr.At(i, 2, 0) = hits[r].e20();
        msErr.At(i, 2, 1) = hits[r].e21();
        msErr.At(i, 2, 2) = hits[r].e22();
        const int mod = es.moduleRow(ht.layer, ::mkfitdev::hitpack::detIDinLayer(hits[r].packed()));
        const auto mi = es.modules[mod];
        norm.At(i, 0, 0) = mi.zdir_x();
        norm.At(i, 1, 0) = mi.zdir_y();
        norm.At(i, 2, 0) = mi.zdir_z();
        dir.At(i, 0, 0) = mi.xdir_x();
        dir.At(i, 1, 0) = mi.xdir_y();
        dir.At(i, 2, 0) = mi.xdir_z();
        pnt.At(i, 0, 0) = mi.pos_x();
        pnt.At(i, 1, 0) = mi.pos_y();
        pnt.At(i, 2, 0) = mi.pos_z();
        matRadl.At(i, 0, 0) = mi.radl();
        matBbxi.At(i, 0, 0) = mi.bbxi();
        failFlag.At(i, 0, 0) = 0;
        hitCpe.hitRow[i] = cpe.rows && es.layers[ht.layer].is_pixel() ? int(r) : -1;
      }
      const MPlexLV<N>* src = &parA;
      const MPlexLS<N>* srcE = &errA;
      if (h == 0) {
        // the long origin -> first-hit step: a geometry-only step to the plane first (mkFit's plane propagation does
        // nSStepsInProp2Plane path refinements), then the material step from there (Jacobians chain)
        propagateHelixToPlaneMPlex<N>(errA, parA, chg, pnt, norm, errQ, parQ, failFlag, N, pfNoMat, &noMat);
        for (int i = 0; i < nBatch; ++i)
          if (active[i] && failFlag.At(i, 0, 0))
            stop(i, kHLRejInvalid);
        src = &parQ;
        srcE = &errQ;
      }
      propagateHelixToPlaneMPlex<N>(
          *srcE, *src, chg, pnt, norm, errP, parP, failFlag, N, pf, &noMat, matRadlPtr, matBbxiPtr, nullptr);
      for (int i = 0; i < nBatch; ++i) {
        if (!active[i])
          continue;
        if (failFlag.At(i, 0, 0)) {
          stop(i, kHLRejInvalid);
          continue;
        }
        // AnalyticalPropagator: |dphi| of the step > MaxDPhi fails; PropagationDirection alongMomentum
        const float dphi = ::mkfitdev::squashPhiGeneral(parP.At(i, 4, 0) - parA.At(i, 4, 0));
        if (alpaka::math::abs(acc, dphi) > cfg.hlMaxDPhi) {
          stop(i, kHLRejDPhi);
          continue;
        }
        const float sth = alpaka::math::sin(acc, parA.At(i, 5, 0));
        const float dx = parP.At(i, 0, 0) - parA.At(i, 0, 0), dy = parP.At(i, 1, 0) - parA.At(i, 1, 0),
                    dz = parP.At(i, 2, 0) - parA.At(i, 2, 0);
        const float fwd = dx * alpaka::math::cos(acc, parA.At(i, 4, 0)) * sth +
                          dy * alpaka::math::sin(acc, parA.At(i, 4, 0)) * sth +
                          dz * alpaka::math::cos(acc, parA.At(i, 5, 0));
        if (fwd < -cfg.hlBackwardTol)
          stop(i, kHLRejBackward);
      }
      // checkHit: SeedFromConsecutiveHitsCreator::checkHit = filter->compatible or true; the LST converter passes no
      // seed comparitor -> true. KFUpdator: the plane-local update of the propagated state with the refitted hit.
      seedUpdate<N>(errP, parP, chg, msErr, msPar, norm, dir, pnt, errA, parA, outChi2, N, pf, hitCpe);
      // KFUpdator returns an invalid state only when R = V + H C H^T cannot be inverted: per step only finite
      // parameters are required (as the device final fit); the covariance is checked once, at the end
      int nActive = 0;
      for (int i = 0; i < nBatch; ++i) {
        if (!active[i])
          continue;
        bool ok = true;
        for (int k = 0; k < 6; ++k)
          ok = ok && ::mkfitdev::isFinite(parA.At(i, k, 0));
        if (ok)
          ++nActive;
        else
          stop(i, kHLRejInvalid);
      }
      if (nActive == 0)
        return;
    }
    for (int i = 0; i < nBatch; ++i) {
      if (!active[i])
        continue;
      bool ok = true;
      for (int k = 0; k < 6; ++k)
        ok = ok && ::mkfitdev::isFinite(errA.At(i, k, k)) && errA.At(i, k, k) > 0.f;
      out[i].status = ok ? kHLOk : kHLRejInvalid;
      out[i].charge = chg.At(i, 0, 0);
      for (int k = 0; k < 6; ++k)
        out[i].par[k] = parA.At(i, k, 0);
      errA.copyOut(i, out[i].err);
    }
  }

  // The creator fit of a batch of seeds; a seed whose exact prior fails in float is fitted again with the capped prior.
  template <idx_t N, typename TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void fitSeedBatch(TAcc const& acc,
                                                   ESView const& es,
                                                   HitSoAConstView hits,
                                                   uint32_t nPixel,
                                                   const SeedFitInput (&seedsIn)[N],
                                                   const int nBatch,
                                                   const int nh,
                                                   LstSeedFitConfig const& cfg,
                                                   SeedFitState (&out)[N],
                                                   SeedFitCpe const& cpe = SeedFitCpe{}) {
    fitHostLike<N>(acc, es, hits, nPixel, seedsIn, nBatch, nh, cfg, false, out, cpe);
    for (int i = 0; i < nBatch; ++i) {
      if (out[i].status != kHLRejInvalid)
        continue;
      const SeedFitInput retryIn[1] = {seedsIn[i]};
      SeedFitState retryOut[1];
      fitHostLike<1>(acc, es, hits, nPixel, retryIn, 1, nh, cfg, true, retryOut, cpe);
      out[i] = retryOut[0];
    }
  }

  // the fitted state into the seed row; a failed seed takes its pixel seed's hits and state if it has one (pT3 / pT5),
  // else it is removed (T5 / T4)
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void lstSeedStore(SeedSoAView seeds,
                                                   const int32_t s,
                                                   PixelSeedRows const& pix,
                                                   SeedFitState const& state) {
    if (state.status != kHLOk) {
      // the host skips the T5 / T4 track candidate and keeps the pixel seed of a pT3 / pT5 (seed = *pixelSeed)
      const int32_t e = pix.pixIdx[s];
      const bool fallback = e >= 0 && e < pix.nStates && pix.states[e].charge() != 0 && pix.states[e].nTotalHits() >= 2;
      if (!fallback) {
        seeds[s].errors().v[0] = std::numeric_limits<float>::quiet_NaN();  // seed_post_cleaning removes it
        return;
      }
      // the pixel seed's hits as the hand-off writes a pLS row (capped at the seed capacity)
      const auto ps = pix.states[e];
      const int np = ps.nTotalHits() < ::mkfitdev::kMaxSeedHits ? ps.nTotalHits() : ::mkfitdev::kMaxSeedHits;
      for (int k = 0; k < np; ++k)
        seeds[s].hits().hot[k] = ps.hits().hot[k];
      seeds[s].nHits() = static_cast<int16_t>(np);
      seeds[s].params() = ps.params();
      seeds[s].errors() = ps.errors();
      seeds[s].charge() = ps.charge();
      return;
    }
    for (int k = 0; k < 6; ++k)
      seeds[s].params().v[k] = state.par[k];
    for (int k = 0; k < 21; ++k)
      seeds[s].errors().v[k] = state.err[k];
    seeds[s].charge() = static_cast<int16_t>(state.charge);
  }

  // the seeds with an outer-tracker hit and at least two hits get the creator fit in batches of kNN seeds; the others
  // (pixel-only, or a single hit) keep their state
  class KernelLstSeedFit {
  public:
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  ESView es,
                                  HitSoAConstView hits,
                                  SeedSoAView seeds,
                                  int32_t n,
                                  LstSeedFitConfig cfg,
                                  PixelSeedRows pix,
                                  SeedFitCpe cpe) const {
      forRowBatches<kNN, ::mkfitdev::kMaxSeedHits + 1>(
          cms::alpakatools::uniform_elements(acc, n),
          [&seeds, &es](int32_t s) {
            const int nh = seeds[s].nHits();
            const auto& hot = seeds[s].hits().hot;
            bool hasOT = false;
            for (int h = 0; h < nh; ++h)
              hasOT = hasOT || (hot[h].index >= 0 && !es.layers[hot[h].layer].is_pixel());
            return hasOT && nh >= 2 ? nh : -1;
          },
          [&acc, &es, &hits, &seeds, &cfg, &pix, &cpe](const int (&batch)[kNN], int nBatch, int nh) {
            SeedFitInput seedsIn[kNN];
            for (int i = 0; i < nBatch; ++i)
              seedsIn[i] = {seeds[batch[i]].hits().hot, 0., 0., cfg.hlPtMin};
            SeedFitState states[kNN];
            fitSeedBatch(acc, es, hits, hits.nPixel(), seedsIn, nBatch, nh, cfg, states, cpe);
            for (int i = 0; i < nBatch; ++i)
              lstSeedStore(seeds, batch[i], pix, states[i]);
          });
    }
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::lstseeds

#endif
