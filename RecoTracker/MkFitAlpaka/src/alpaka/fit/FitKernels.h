#ifndef RecoTracker_MkFitAlpaka_src_alpaka_fit_FitKernels_h
#define RecoTracker_MkFitAlpaka_src_alpaka_fit_FitKernels_h

// mkFit final fit (MkBuilder::fit_tracks, final_fit::propagate_update) in stage kernels, which fit batches of kNN tracks
// with the same hit count as MkFitCore, whose backward sub-steps act on a whole batch.

#include <cstdint>
#include <limits>
#include <type_traits>

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESConfig.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESView.h"
#include "RecoTracker/MkFitAlpaka/interface/fit/CpeGeneric.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/HitSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/math/HitConstants.h"
#include "RecoTracker/MkFitAlpaka/interface/math/MathUtils.h"
#include "RecoTracker/MkFitAlpaka/interface/matriplex/MatriplexBackend.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackHitStatesSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackSoA.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/PropagationFlagsAdapter.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/RowBatches.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/fit/FitTracks.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/prop/KalmanUtilsMPlex.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/prop/PropagationMPlex.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::fit {

  using ::mkfitdev::HitSoAConstView;
  using ::mkfitdev::TrackSoAView;

  // Per-thread scratch in global memory, element (h, t) at h * stride + t (coalesced across tracks).
  struct FitScratch {
    float* key;      // reFitIndices sort key, then the outlier scorer
    float* chi2f;    // per fwd step chi2 (MkFitCore chi2fwd)
    float* chi2b;    // per bkw step chi2 (MkFitCore chi2bkwd)
    int16_t* order;  // reFitIndices output: positions in the hit list, ascending key
    int32_t* meta;   // between the stages: [0, stride) nFH, [stride, 2 stride) refit flag
    int stride;
    // the per-hit states (storeHitStates, kStates) of track t: hitStates[t]; between the passes of a fit, the entry
    // of a fitted hit holds the forward updated local state there (MkFitter m_fwdLocPar / m_fwdLocErr / m_fwdPzSign)
    ::mkfitdev::TrackHitStates* hitStates = nullptr;
  };

  struct FitHitAccess {
    ESView es;
    HitSoAConstView hits;
    uint32_t nPixel;
    ::mkfitdev::cpe::CpeTables cpe;               // device CPE tables (used when kCpe)
    const ::mkfitdev::cpe::ClusterCpe* clusters;  // [nPixel] per pixel hit (used when kCpe)

    ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE uint32_t row(int layer, int index) const {
      return (es.layers[layer].is_pixel() ? 0u : nPixel) + static_cast<uint32_t>(index);
    }
  };

  // MkFitter::reFitIndices: MkFitCore's std::map<float, vector<int>> order (ascending key, ties in insertion order) by
  // a stable insertion; r2 and the key use the fma of MkFitCore's x86-64-v3 build, since the key decides the fit order.
  template <typename TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE int reFitIndices(
      TAcc const& acc, FitHitAccess const& ha, TrackSoAView trk, int t, FitScratch const& sc, int& nOverflow) {
    const int nTot = trk[t].nTotalHits();
    const auto& hot = trk[t].hits().hot;
    float minR2 = std::numeric_limits<float>::max();
    float zMinR = 0.f;
    for (int m = nTot - 1; m >= 0; --m) {
      if (hot[m].index < 0)
        continue;
      const uint32_t r = ha.row(hot[m].layer, hot[m].index);
      const float x = ha.hits[r].x(), y = ha.hits[r].y(), z = ha.hits[r].z();
      const float R2 = alpaka::math::fma(acc, x, x, y * y);
      if (R2 < minR2) {
        minR2 = R2;
        zMinR = z;
      }
    }
    int n = 0;
    for (int m = nTot - 1; m >= 0; --m) {
      if (hot[m].index < 0)
        continue;
      if (n >= ::mkfitdev::kMaxTrkHits) {
        ++nOverflow;
        break;
      }
      const uint32_t r = ha.row(hot[m].layer, hot[m].index);
      const float x = ha.hits[r].x(), y = ha.hits[r].y();
      const float r2 = alpaka::math::fma(acc, x, x, y * y);
      const float z = ha.hits[r].z() - zMinR;
      const float k = alpaka::math::fma(acc, -z, z, -r2);
      int p = n;
      while (p > 0 && sc.key[(p - 1) * sc.stride + t] > k) {
        sc.key[p * sc.stride + t] = sc.key[(p - 1) * sc.stride + t];
        sc.order[p * sc.stride + t] = sc.order[(p - 1) * sc.stride + t];
        --p;
      }
      sc.key[p * sc.stride + t] = k;
      sc.order[p * sc.stride + t] = static_cast<int16_t>(m);
      ++n;
    }
    return n;
  }

  // The CPE functor of kalmanOperationPlaneLocal: slot n with a pixel hit (do_cpe >= 0) gets the device
  // PixelCPEGeneric (x, y, exx, exy, eyy) for the local track angles.
  template <idx_t N>
  struct FitCpe {
    static constexpr bool enabled = true;
    ::mkfitdev::cpe::CpeTables tables;
    const ::mkfitdev::cpe::ClusterCpe* clusters;
    int hitRow[N];
    ALPAKA_FN_HOST_ACC bool operator()(int n, const float (&ltp)[6], float (&lh)[5]) const {
      if (hitRow[n] < 0)
        return false;
      return ::mkfitdev::cpe::cpeTrackAngles(tables, clusters[hitRow[n]], ltp[1], ltp[2], lh);
    }
  };

  template <bool kCpe, idx_t N>
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE auto const& pickCpe(FitCpe<N> const& c, NoCpe const& z) {
    if constexpr (kCpe)
      return c;
    else
      return z;
  }

  // The local state at a hit for TrackSoA outer (MkFitter::storeHitStates); usable: finite parameters, variances > 0.
  template <idx_t N>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool fillLocalState(
      float (&par)[5], float (&err)[15], const MPlex5V<N>& lp, const MPlex5S<N>& le, const int n) {
    bool fin = true;
    for (int i = 0; i < 5; ++i) {
      par[i] = lp.constAt(n, i, 0);
      for (int j = 0; j <= i; ++j)
        err[i * (i + 1) / 2 + j] = le.constAt(n, i, j);
      const float d = err[i * (i + 3) / 2];
      fin = fin && ::mkfitdev::isFinite(par[i]) && ::mkfitdev::isFinite(d) && d > 0.f;
    }
    return fin;
  }

  // MkFitter::storeHitStates: the smoothed state at the h-th hit of the backward pass, as KFTrajectorySmoother: the
  // forward updated state at the outermost hit, the backward updated state at the innermost one, and in between the
  // combination of the forward updated and the backward predicted state (bkPar / bkErr: the backward pass's state).
  template <idx_t N>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void storeHitStates(FitScratch const& sc,
                                                     const int (&tl)[N],
                                                     const int nProc,
                                                     const int h,
                                                     const int nFoundHits,
                                                     const MPlex5V<N>& bkPar,
                                                     const MPlex5S<N>& bkErr,
                                                     const MPlexQI<N>& bkPzSign,
                                                     const MPlexQF<N>& bkChi2) {
    using mkfit::HitStateOnTrack;
    const bool outermost = h == 0, innermost = h == nFoundHits - 1;
    int hot[N];
    MPlex5V<N> fwdLocPar;
    MPlex5S<N> fwdLocErr;
    MPlexQI<N> fwdPzSign;
    for (int s = 0; s < N; ++s) {
      const int t = tl[s < nProc ? s : 0];
      hot[s] = sc.order[h * sc.stride + t];
      HitStateOnTrack const& f = sc.hitStates[t].states[hot[s]];
      for (int i = 0; i < 5; ++i) {
        fwdLocPar.At(s, i, 0) = f.par[i];
        for (int j = 0; j <= i; ++j)
          fwdLocErr.At(s, i, j) = f.err[i * (i + 1) / 2 + j];
      }
      fwdPzSign.At(s, 0, 0) = f.pzSign;
    }
    MPlex5V<N> sPar;
    MPlex5S<N> sErr;
    MPlexQI<N> ok(0);
    const MPlex5V<N>* xs = &sPar;
    const MPlex5S<N>* cs = &sErr;
    const MPlexQI<N>* pz = &bkPzSign;
    signed char kind = HitStateOnTrack::Combined;
    if (outermost) {
      xs = &fwdLocPar;
      cs = &fwdLocErr;
      pz = &fwdPzSign;
      kind = HitStateOnTrack::ForwardOnly;
    } else if (innermost) {
      xs = &bkPar;
      cs = &bkErr;
      kind = HitStateOnTrack::BackwardOnly;
    } else {
      final_fit::smooth_local_states(fwdLocPar, fwdLocErr, bkPar, bkErr, sPar, sErr, ok, nProc);
    }
    for (int n = 0; n < nProc; ++n) {
      HitStateOnTrack& o = sc.hitStates[tl[n]].states[hot[n]];
      o.valid = fillLocalState(o.par, o.err, *xs, *cs, n) && (kind != HitStateOnTrack::Combined || ok.constAt(n, 0, 0));
      o.pzSign = pz->constAt(n, 0, 0);
      o.kind = kind;
      // a smoothed state that cannot be used: the forward updated state at this hit instead, else the backward one
      if (!o.valid && !outermost) {
        o.valid = fillLocalState(o.par, o.err, fwdLocPar, fwdLocErr, n);
        o.pzSign = fwdPzSign.constAt(n, 0, 0);
        o.kind = HitStateOnTrack::ForwardOnly;
      }
      if (!o.valid && !innermost) {
        o.valid = fillLocalState(o.par, o.err, bkPar, bkErr, n);
        o.pzSign = bkPzSign.constAt(n, 0, 0);
        o.kind = HitStateOnTrack::BackwardOnly;
      }
      // MkFitter m_fwdChi2Outer: the forward pass's chi2 at the outermost hit
      o.chi2 = outermost ? sc.chi2f[(nFoundHits - 1) * sc.stride + tl[n]] : bkChi2.constAt(n, 0, 0);
    }
  }

  // MkFitter::fwdFitFitTracks / bkReFitFitTracks + reFitOutputTracks: no material on a pass's first hit, no charge
  // write-back, a non-finite chi2 keeps the old state (failed fit after bkw); kBkw a template: fwd skips sub-step code.
  // kStates: the per-hit states (storeHitStates) in sc.hitStates.
  template <idx_t N, bool kCpe, bool kBkw, bool kStates>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void fitDirection(FitHitAccess const& ha,
                                                   PropagationFlags const& pfIn,
                                                   TrackSoAView trk,
                                                   const int (&tl)[N],
                                                   const int nProc,
                                                   FitScratch const& sc,
                                                   const int nFH,
                                                   float* chi2Out) {
    constexpr bool bkw = kBkw;
    MPlexLS<N> errA, errB;
    MPlexLV<N> parA, parB;
    MPlexQI<N> chg, failFlag, noMat;
    MPlexQF<N> outChi2;
    MPlexHS<N> msErr;
    MPlexHV<N> msPar, norm, dir, pnt;
    MPlexQF<N> matRadl(0.0f), matBbxi(0.0f), msRefP(1.0f);
    float chi2[N];

    const ::mkfitdev::RefitConfig rc = ha.es.config->refit;
    PropagationFlags pf = pfIn;
    if (rc.elossSignFromPass) {
      pf.eloss_by_pass = true;
      pf.eloss_outward = !bkw;
    }
    const MPlexQF<N>* matRadlPtr = rc.materialPerModule ? &matRadl : nullptr;
    const MPlexQF<N>* matBbxiPtr = rc.materialPerModule ? &matBbxi : nullptr;
    const MPlexQF<N>* msRefPtr = (bkw && rc.bkwMsFixedMomentum) ? &msRefP : nullptr;

    for (int s = 0; s < N; ++s) {
      const int t = tl[s < nProc ? s : 0];
      for (int k = 0; k < 6; ++k)
        parA.At(s, k, 0) = trk[t].params().v[k];
      errA.copyIn(s, trk[t].errors().v);
      chg.At(s, 0, 0) = trk[t].charge();
      failFlag.At(s, 0, 0) = 0;
      chi2[s] = 0.f;
    }
    errA.scale(100.0f);
    if constexpr (bkw) {
      // bkReFitFitTracks ms_ref_p: |p| of the backward pass's start state (the forward result), per track
      if (rc.bkwMsFixedMomentum) {
        for (int s = 0; s < N; ++s) {
          const float ipt = parA.constAt(s, 3, 0), sT = std::sin(parA.constAt(s, 5, 0));
          msRefP.At(s, 0, 0) = (s < nProc && ipt > 0.f && sT > 0.f) ? 1.f / (ipt * sT) : 1.f;
        }
      }
    }

    using CpeT = std::conditional_t<kCpe, FitCpe<N>, NoCpe>;
    [[maybe_unused]] FitCpe<N> cpe{ha.cpe, ha.clusters, {}};
    [[maybe_unused]] const NoCpe noCpe{};
    CpeT const& cpeObj = pickCpe<kCpe>(cpe, noCpe);
    if constexpr (!bkw) {
      // fit_tracks: the track's OuterHitState (and its HitStateOnTrack entries) is reset for every fit
      for (int s = 0; s < nProc; ++s) {
        trk[tl[s]].outer() = ::mkfitdev::TrackOuterState{{}, {}, {}, {}, {}, 0.f, -1, 0, 0, 0};
        if constexpr (kStates) {
          const int nTot = trk[tl[s]].nTotalHits();
          for (int p = 0; p < nTot; ++p)
            sc.hitStates[tl[s]].states[p] = mkfit::HitStateOnTrack{};
        }
      }
    }
    LocalStatesOut<N> loc;
    MPlex5V<N> lPar;
    MPlex5S<N> lErr;
    MPlexQI<N> lPz;
    for (int h = 0; h < nFH; ++h) {
      const bool innermost = bkw && h == nFH - 1;
      const bool outermost = bkw ? h == 0 : h == nFH - 1;
      // the updated local state at the outermost hit (MkFitter keepLoc / keepBkLoc); with the per-hit states at every
      // hit, the backward pass's predicted one between the end hits
      loc = LocalStatesOut<N>{};
      const LocalStatesOut<N>* locPtr = nullptr;
      if (kStates || outermost) {
        if (kStates && bkw && !outermost && !innermost) {
          loc.predPar = &lPar;
          loc.predErr = &lErr;
        } else {
          loc.updPar = &lPar;
          loc.updErr = &lErr;
        }
        loc.pzSign = &lPz;
        locPtr = &loc;
      }
      for (int s = 0; s < N; ++s) {
        const int sl = s < nProc ? s : 0;
        const int t = tl[sl];
        const auto& hot = trk[t].hits().hot;
        const int pos = bkw ? h : nFH - 1 - h;
        const int m = sc.order[pos * sc.stride + t];
        const int layer = hot[m].layer;
        const uint32_t r = ha.row(layer, hot[m].index);
        // = pack::loadHit + pack::loadModulePlane (src/alpaka/Packers.h, HitSoA form; same stores). Kept inline: routing
        // it through Packers changes GCC's N = 8 code generation of this kernel at rounding level.
        msPar.At(s, 0, 0) = ha.hits[r].x();
        msPar.At(s, 1, 0) = ha.hits[r].y();
        msPar.At(s, 2, 0) = ha.hits[r].z();
        msErr.At(s, 0, 0) = ha.hits[r].e00();
        msErr.At(s, 1, 0) = ha.hits[r].e10();
        msErr.At(s, 1, 1) = ha.hits[r].e11();
        msErr.At(s, 2, 0) = ha.hits[r].e20();
        msErr.At(s, 2, 1) = ha.hits[r].e21();
        msErr.At(s, 2, 2) = ha.hits[r].e22();
        const int mod = ha.es.moduleRow(layer, ::mkfitdev::hitpack::detIDinLayer(ha.hits[r].packed()));
        const auto mi = ha.es.modules[mod];
        norm.At(s, 0, 0) = mi.zdir_x();
        norm.At(s, 1, 0) = mi.zdir_y();
        norm.At(s, 2, 0) = mi.zdir_z();
        dir.At(s, 0, 0) = mi.xdir_x();
        dir.At(s, 1, 0) = mi.xdir_y();
        dir.At(s, 2, 0) = mi.xdir_z();
        pnt.At(s, 0, 0) = mi.pos_x();
        pnt.At(s, 1, 0) = mi.pos_y();
        pnt.At(s, 2, 0) = mi.pos_z();
        matRadl.At(s, 0, 0) = mi.radl();
        matBbxi.At(s, 0, 0) = mi.bbxi();
        noMat.At(s, 0, 0) = (pos == (bkw ? 0 : nFH - 1)) ? 1 : 0;
        if constexpr (kCpe)
          cpe.hitRow[s] = (s < nProc && ha.es.layers[layer].is_pixel()) ? int(r) : -1;  // do_cpe
      }

      // final_fit::propagate_update; the backward pass (pass.n_sub = bkw_sub_steps) sub-steps the lanes off their plane
      final_fit::propagate_update<N, CpeT, bkw, bkw && kStates>(errA,
                                                                parA,
                                                                chg,
                                                                msErr,
                                                                msPar,
                                                                norm,
                                                                dir,
                                                                pnt,
                                                                errB,
                                                                parB,
                                                                failFlag,
                                                                outChi2,
                                                                nProc,
                                                                pf,
                                                                bkw ? rc.bkwSubSteps : 1,
                                                                &noMat,
                                                                cpeObj,
                                                                matRadlPtr,
                                                                matBbxiPtr,
                                                                msRefPtr,
                                                                locPtr);
      if constexpr (!bkw) {
        if constexpr (kStates) {
          // the forward updated state, kept in the hit's entry for the backward pass
          for (int s = 0; s < nProc; ++s) {
            const int t = tl[s];
            auto& f = sc.hitStates[t].states[sc.order[(nFH - 1 - h) * sc.stride + t]];
            fillLocalState(f.par, f.err, lPar, lErr, s);
            f.pzSign = lPz.constAt(s, 0, 0);
          }
        }
        if (outermost) {
          // the outer state: the forward updated state at the outermost hit, with its chi2 increment
          for (int s = 0; s < nProc; ++s) {
            const int t = tl[s];
            auto& o = trk[t].outer();
            o.valid = fillLocalState(o.par, o.err, lPar, lErr, s);
            o.pzSign = int8_t(lPz.constAt(s, 0, 0));
            o.kind = 1;
            o.chi2 = outChi2.At(s, 0, 0);
            o.hot = int16_t(sc.order[(nFH - 1 - h) * sc.stride + t]);
            for (int i = 0; i < 3; ++i) {
              o.pos[i] = pnt.constAt(s, i, 0);
              o.xdir[i] = dir.constAt(s, i, 0);
              o.zdir[i] = norm.constAt(s, i, 0);
            }
          }
        }
      } else if (outermost) {
        // the outer state, where the forward one is not usable: the backward updated state at that hit
        for (int s = 0; s < nProc; ++s) {
          auto& o = trk[tl[s]].outer();
          if (!o.valid && !innermost) {
            o.valid = fillLocalState(o.par, o.err, lPar, lErr, s);
            o.pzSign = int8_t(lPz.constAt(s, 0, 0));
            o.kind = 2;
          }
        }
      }
      if constexpr (bkw && kStates)
        storeHitStates(sc, tl, nProc, h, nFH, lPar, lErr, lPz, outChi2);
      errA = errB;
      parA = parB;
      for (int s = 0; s < nProc; ++s) {
        chi2[s] += outChi2.At(s, 0, 0);  // m_Chi2.add(outChi2)
        chi2Out[h * sc.stride + tl[s]] = outChi2.At(s, 0, 0);
      }
    }

    for (int s = 0; s < nProc; ++s) {
      const int t = tl[s];
      if (!::mkfitdev::isFinite(chi2[s])) {  // reFitOutputTracks
        if (bkw)
          trk[t].chi2() = -1.f;
        continue;
      }
      for (int k = 0; k < 6; ++k)
        trk[t].params().v[k] = parA.At(s, k, 0);
      errA.copyOut(s, trk[t].errors().v);
      trk[t].chi2() = chi2[s];
    }
  }

  // MkBuilder::fit_tracks outlier block for one track, as MkFitCore's walk of a std::multimap keyed by -scorer; returns
  // the hits removed. An outlier kept by the minimum hit count with no other hit removed is a failed fit (chi2 = -1).
  constexpr float kEndHitChi2Cut = 20.f;
  ALPAKA_FN_ACC ALPAKA_FN_INLINE int removeOutliers(TrackSoAView trk, int t, FitScratch const& sc, int nFH) {
    float* scorer = sc.key;  // the sort keys are no longer needed
    for (int j = 0; j < nFH; ++j) {
      float& chi2Fwd = sc.chi2f[j * sc.stride + t];
      float& chi2Bkwd = sc.chi2b[(nFH - 1 - j) * sc.stride + t];
      if (!::mkfitdev::isFinite(chi2Fwd))
        chi2Fwd = 1000000;
      if (!::mkfitdev::isFinite(chi2Bkwd))
        chi2Bkwd = 1000000;
      scorer[j * sc.stride + t] = chi2Fwd + chi2Bkwd;
    }
    float pt = 1.f / trk[t].params().v[3];  // Track::pT() of the refitted state
    pt = pt < 0.f ? -pt : pt;
    // the hits passing the cut, as a bit mask (nFH <= kMaxTrkHits = 64)
    uint64_t passMask = 0;
    for (int j = 0; j < nFH; ++j) {
      const float sj = scorer[j * sc.stride + t];
      const float chi2Fwd = sc.chi2f[j * sc.stride + t];
      const float chi2Bkwd = sc.chi2b[(nFH - 1 - j) * sc.stride + t];
      if ((j == 0 && chi2Bkwd > kEndHitChi2Cut) || (j == nFH - 1 && chi2Fwd > kEndHitChi2Cut) ||
          (pt > 1 && sj > 20 && chi2Fwd > 8 && chi2Bkwd > 8) || (pt <= 1 && sj > 15 && chi2Fwd > 7 && chi2Bkwd > 7))
        passMask |= uint64_t(1) << j;
    }
    // a passing hit is removed when fewer than nFH - 3 passing hits precede it in the walk (removals so far)
    int nRemoved = 0;
    bool blocked = false;
    for (int j = 0; j < nFH; ++j) {
      if (!(passMask >> j & 1))
        continue;
      const float kj = -scorer[j * sc.stride + t];
      int rank = 0;  // position in the multimap walk among passing entries
      for (int j2 = 0; j2 < nFH; ++j2) {
        const float k2 = -scorer[j2 * sc.stride + t];
        if ((passMask >> j2 & 1) && (k2 < kj || (k2 == kj && j2 < j)))
          ++rank;
      }
      if (rank >= nFH - 3) {
        blocked = true;  // 3 hits is the minimum
        continue;
      }
      // removeHit(sortedIdxs[nFH - 1 - j]): sortedIdxs = reFitIndices output (first nFH entries)
      const int m = sc.order[(nFH - 1 - j) * sc.stride + t];
      auto& hot = trk[t].hits().hot[m];
      hot.index = ::mkfitdev::fitOutlierIdx(hot.index);
      trk[t].nFoundHits() = trk[t].nFoundHits() - 1;
      ++nRemoved;
    }
    if (blocked && nRemoved == 0)
      trk[t].chi2() = -1.f;
    return nRemoved;
  }

  // MkBuilder::fit_tracks: TrackerInfo::prop_config().final_fit_pflags and the final fit's FinalFitFlags from the ES
  // (b_field_at_mid, radial_field_corr); final_fit selects the final fit's own sequences (final_fit:: in FinalFit.cc)
  ALPAKA_FN_ACC ALPAKA_FN_INLINE PropagationFlags refitKernelFlags(ESView const& es) {
    const ::mkfitdev::RefitConfig& rc = es.config->refit;
    PropagationFlags pf = ::mkfitdev::prop::propagationFlags(es, ::mkfitdev::prop::PropStage::FinalFit);
    pf.b_field_at_mid = rc.bFieldAtMid;
    pf.radial_field_corr = rc.radialFieldCorr;
    pf.final_fit = true;
    return pf;
  }

  struct FitTally {
    int nOverflow = 0, nMismatch = 0;
  };

  // The hits a fit of track t uses (MkBuilder::fittracks groups by the hits with index >= 0); nFoundHits() also counts
  // kHitCCCFilterIdx entries, which have no hit to fit: a difference is counted.
  template <typename TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE int fitHitCount(
      TAcc const& acc, FitHitAccess const& ha, TrackSoAView trk, int t, FitScratch const& sc, FitTally& tally) {
    const int n = reFitIndices(acc, ha, trk, t, sc, tally.nOverflow);
    if (trk[t].nFoundHits() != n)
      ++tally.nMismatch;
    return n;
  }

  // The outlier rounds of one track (MkBuilder::fittracks remap loop, N = 1) until a round removes no hit.
  template <bool kCpe, bool kStates, typename TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void outliersAndRefit(TAcc const& acc,
                                                       FitHitAccess const& ha,
                                                       PropagationFlags const& pf,
                                                       TrackSoAView trk,
                                                       int t,
                                                       FitScratch const& sc,
                                                       int nFH,
                                                       FitTally& tally) {
    const int tl[1] = {t};
    int nRemoved = removeOutliers(trk, t, sc, nFH);
    // remap: tracks that lost hits are refitted with nFoundHits - n_removed hits (> 2 always holds)
    while (nRemoved > 0 && nFH - nRemoved > 2) {
      nFH = fitHitCount(acc, ha, trk, t, sc, tally);
      fitDirection<1, kCpe, false, kStates>(ha, pf, trk, tl, 1, sc, nFH, sc.chi2f);
      fitDirection<1, kCpe, true, kStates>(ha, pf, trk, tl, 1, sc, nFH, sc.chi2b);
      nRemoved = removeOutliers(trk, t, sc, nFH);
    }
  }

  template <typename TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void addTally(TAcc const& acc, FitCounters* counters, FitTally const& y) {
    if (y.nOverflow)
      alpaka::atomicAdd(acc, &counters->nOverflow, y.nOverflow, alpaka::hierarchy::Blocks{});
    if (y.nMismatch)
      alpaka::atomicAdd(acc, &counters->nHitCountMismatch, y.nMismatch, alpaka::hierarchy::Blocks{});
  }

  // Row count: host value, or the device count clamped to the capacity.
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE int fitRowCount(int nTracks, const int32_t* nTracksDev) {
    if (nTracksDev == nullptr)
      return nTracks;
    const int n = *nTracksDev;
    return n < 0 ? 0 : (n > nTracks ? nTracks : n);
  }

  // The stages of the fit: 0 reFitIndices, 1/2 forward/backward fit, then per outlier round 3 removal + reFitIndices,
  // 4/5 refit of the flagged tracks. The fits take batches of kNN tracks.
  template <int kStage, bool kCpe, bool kStates>
  class KernelFinalFitStage {
  public:
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  FitHitAccess ha,
                                  TrackSoAView trk,
                                  int nTracks,
                                  const int32_t* nTracksDev,
                                  FitScratch sc,
                                  FitCounters* counters,
                                  int round = 0) const {
      const auto rows = cms::alpakatools::uniform_elements(acc, fitRowCount(nTracks, nTracksDev));
      int32_t* nFHs = sc.meta;
      int32_t* refit = sc.meta + sc.stride;
      if constexpr (kStage == 0 || kStage == 3) {
        FitTally tally;
        for (int32_t t : rows) {
          if constexpr (kStage == 3) {
            if (round > 0 && refit[t] == 0)
              continue;
            const int nRemoved = removeOutliers(trk, t, sc, nFHs[t]);
            refit[t] = nRemoved > 0 && nFHs[t] - nRemoved > 2;
            if (refit[t] == 0)
              continue;
          }
          nFHs[t] = fitHitCount(acc, ha, trk, t, sc, tally);
        }
        addTally(acc, counters, tally);
      } else {
        constexpr bool bkw = kStage == 2 || kStage == 5;
        constexpr bool allTracks = kStage == 1 || kStage == 2;
        const PropagationFlags pf = refitKernelFlags(ha.es);
        forRowBatches<kNN, ::mkfitdev::kMaxTrkHits + 1>(
            rows,
            [nFHs, refit](int32_t t) { return allTracks || refit[t] ? nFHs[t] : -1; },
            [&ha, &pf, &trk, &sc](const int (&batch)[kNN], int nBatch, int nFH) {
              fitDirection<kNN, kCpe, bkw, kStates>(ha, pf, trk, batch, nBatch, sc, nFH, bkw ? sc.chi2b : sc.chi2f);
            });
      }
    }
  };

  // The tracks still refitted after the staged rounds (refit[t] != 0) continue in one tail kernel.
  constexpr int kStagedOutlierRounds = 6;
  template <bool kCpe, bool kStates>
  class KernelFinalFitTail {
  public:
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  FitHitAccess ha,
                                  TrackSoAView trk,
                                  int nTracks,
                                  const int32_t* nTracksDev,
                                  FitScratch sc,
                                  FitCounters* counters) const {
      const PropagationFlags pf = refitKernelFlags(ha.es);
      const int nRows = fitRowCount(nTracks, nTracksDev);
      const int32_t* nFHs = sc.meta;
      const int32_t* refit = sc.meta + sc.stride;
      for (int32_t t : cms::alpakatools::uniform_elements(acc, nRows)) {
        if (refit[t] == 0)
          continue;
        FitTally tally;
        outliersAndRefit<kCpe, kStates>(acc, ha, pf, trk, t, sc, nFHs[t], tally);
        addTally(acc, counters, tally);
      }
    }
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::fit

#endif
