#ifndef RecoTracker_MkFitAlpaka_src_alpaka_bkfit_BkFitKernel_h
#define RecoTracker_MkFitAlpaka_src_alpaka_bkfit_BkFitKernel_h

// Backward fit of every seed's best candidate: MkBuilder::fit_cands (usePropToPlane, no PCA) via MkFinder's bkFit*
// functions; the MkFinderV2p2 fit is in BkFitV2p2.h. Slots are independent, so the N-wide grouping changes no result.

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/CandEngineTypes.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/CandTypes.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/CandsSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/HitSoA.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/Packers.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/bkfit/BkFitTypes.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/bkfit/BkFitV2p2.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/prop/KalmanUtilsMPlex.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/prop/PropagationMPlex.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev {

  // ---- the MkFitCore algorithm, generic over where candidates / nodes / hits come from ----
  // TIO: see BkFitCandsIO (c = candidate id, k = node index in its pool); candPt is of the INPUT state.
  template <idx_t N, typename TIO>
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void bkFitFitTracksProp2Plane(const TIO& io,
                                                                    const int (&cand)[N],
                                                                    const int N_proc,
                                                                    const PropagationFlags& pflags,
                                                                    const ::mkfitdev::bkfit::OutlierParams& outl) {
    MPlexLS<N> errC, errP;
    MPlexLV<N> parC, parP;
    MPlexQI<N> chg(0);
    MPlexQF<N> chi2;
    int curNode[N];

    // ---- MkFinder::bkFitInputTracks(EventOfCombCandidates&, beg, end) ----
    // every slot is loaded (the free ones repeat cand[0]), so the full-width operations read no unset lanes
    for (int i = 0; i < N; ++i)
      io.loadCand(cand[i], errC, parC, chg, i);
    for (int i = 0; i < N_proc; ++i)
      curNode[i] = io.lastNode(cand[i]);
    chi2.setVal(0);      // MkFitCore: m_Chi2.setVal(0)
    errC.scale(100.0f);  // MkFitCore: m_Err[iC].scale(100.0f)

    // ---- MkFinder::bkFitFitTracksProp2Plane ----
    MPlexQF<N> tmp_chi2(0.0f);
    MPlexQI<N> failFlag(0);
    int done_flag[N];
    for (int i = 0; i < N; ++i)
      done_flag[i] = 0;
    MPlexHV<N> plNrm(0.0f);
    MPlexHV<N> plDir(0.0f);
    MPlexHV<N> plPnt(0.0f);
    MPlexHS<N> msErr(0.0f);
    MPlexHV<N> msPar(0.0f);
    int nOutliers[N];  // hits removed as outliers per slot (backward-fit outlier rejection)
    for (int i = 0; i < N; ++i)
      nOutliers[i] = 0;

    int done_count = 0;
    while (done_count != N_proc) {
      int fitNode[N];  // HoT node fitted in this step, -1 if none
      for (int i = 0; i < N; ++i)
        fitNode[i] = -1;
      int here_count = 0;
      for (int i = 0; i < N_proc; ++i) {
        if (done_flag[i])
          continue;

        // skip invalid hits
        while (curNode[i] >= 0 && io.nodeIndex(cand[i], curNode[i]) < 0) {
          curNode[i] = io.nodePrev(cand[i], curNode[i]);
        }

        if (curNode[i] < 0) {
          // Mark as done and copy out (chi2 = backward-fit chi2 only).
          done_flag[i] = 1;
          ++done_count;
          // Outliers became misses: the hole and overlap counts follow before the score.
          if (nOutliers[i] > 0)
            io.recountHolesAndOverlaps(cand[i]);
          io.storeCand(cand[i], errC, parC, chg, chi2.At(i, 0, 0), i);
        } else {
          // Same-layer run collapsed to its earliest node (overlap hits skipped).
          const int layer = io.nodeLayer(cand[i], curNode[i]);
          while (io.nodePrev(cand[i], curNode[i]) >= 0 &&
                 io.nodeLayer(cand[i], io.nodePrev(cand[i], curNode[i])) == layer)
            curNode[i] = io.nodePrev(cand[i], curNode[i]);

          io.loadHit(cand[i], curNode[i], msErr, msPar, plNrm, plDir, plPnt, i);

          fitNode[i] = curNode[i];
          ++here_count;

          curNode[i] = io.nodePrev(cand[i], curNode[i]);
        }
      }

      if (done_count == N_proc)
        break;
      if (here_count == 0)
        continue;

      // The propagation fail flag is not checked, as in MkFitCore.
      failFlag.setVal(0);
      const MPlexQI<N> chgPrev = chg;
      propagateHelixToPlaneMPlex(errC, parC, chg, plPnt, plNrm, errP, parP, failFlag, N_proc, pflags);
      kalmanOperationPlaneLocal(KFO_Calculate_Chi2 | KFO_Update_Params | KFO_Local_Cov,
                                errP,
                                parP,
                                chg,
                                msErr,
                                msPar,
                                plNrm,
                                plDir,
                                plPnt,
                                errC,
                                parC,
                                tmp_chi2,
                                N_proc);
      kalmanCheckChargeFlip(parC, chg, N_proc);

      // outlier rejection (MkFinder.cc bkFitFitTracksProp2Plane): the hit becomes a missing hit and the
      // propagated state is kept. Negated comparison on purpose: a NaN chi2 is not treated as an outlier.
      if (outl.chi2 > 0.f) {
        for (int i = 0; i < N_proc; ++i) {
          if (fitNode[i] < 0 || !(tmp_chi2.At(i, 0, 0) > outl.chi2) || nOutliers[i] >= outl.maxOutliers ||
              io.candPt(cand[i]) < outl.minPt)
            continue;
          errC.copySlot(i, errP);
          parC.copySlot(i, parP);
          chg.At(i, 0, 0) = chgPrev.constAt(i, 0, 0);
          tmp_chi2.At(i, 0, 0) = 0.f;
          io.markOutlier(cand[i], fitNode[i]);
          ++nOutliers[i];
        }
      }

      // update chi2 (MkFinder.cc)
      chi2.add(tmp_chi2);
    }
  }

  // TrackCand copy-out of bkFitFitTracksProp2Plane: chi2, then the score if chi2 is finite, with the post-backward-fit
  // scorer (m_post_bkfit_track_scorer: 'default' here, SupportedConfig) of the copied-out state
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void bkFitScore(::mkfitdev::CandBook& book,
                                                      float chi2,
                                                      const ::mkfitdev::CandState& st) {
    book.chi2 = chi2;
    if (isFinite(chi2)) {
      const float pt = std::abs(1.f / st.par[3]);  // TrackBase::pT()
      book.score = ::mkfitdev::getScoreCand(book, pt, st.nSeedHits);
    }
  }

  // ---- production IO: clone-engine SoAs + the engine's hit inputs ----
  // Candidate id = seed s, best candidate in slot (s, curBuf, 0) with its compactified HoT chain; hits read as K3 does.
  struct BkFitCandsIO {
    ::mkfitdev::SeedCandsSoA::ConstView seeds;
    ::mkfitdev::CandSlotsSoA::View slots;
    ::mkfitdev::CandHotsSoA::View hots;  // written only by markOutlier
    ::mkfitdev::EngineHitInputs in;

    ALPAKA_FN_HOST_ACC bool active(int s) const { return seeds[s].nCands() > 0 && seeds[s].overflowBits() == 0; }
    ALPAKA_FN_HOST_ACC int row(int s) const { return ::mkfitdev::candSlotRow(s, seeds[s].curBuf(), 0); }
    ALPAKA_FN_HOST_ACC const ::mkfitdev::HoTNode& node(int s, int k) const {
      return hots[::mkfitdev::hotNodeRow(seeds, s, k)].node();
    }

    template <idx_t N>
    ALPAKA_FN_HOST_ACC void loadCand(int s, MPlexLS<N>& err, MPlexLV<N>& par, MPlexQI<N>& chg, int n) const {
      const ::mkfitdev::CandState& st = slots.metadata().addressOf_state()[row(s)];
      err.copyIn(n, st.err);
      par.copyIn(n, st.par);
      chg.At(n, 0, 0) = st.charge;
    }
    ALPAKA_FN_HOST_ACC int lastNode(int s) const { return slots[row(s)].book().lastHitIdx; }
    // TrackCand::pT() of the candidate as stored (the input state: the copy-out happens at the end)
    ALPAKA_FN_HOST_ACC float candPt(int s) const { return std::abs(1.f / slots[row(s)].state().par[3]); }
    ALPAKA_FN_HOST_ACC void markOutlier(int s, int k) const {
      ::mkfitdev::CandHotsSoA::View hv = hots;
      hv[::mkfitdev::hotNodeRow(seeds, s, k)].node().index = ::mkfitdev::kHitMissIdx;
      ::mkfitdev::CandSlotsSoA::View sv = slots;
      ::mkfitdev::CandBook& b = sv[row(s)].book();
      b.nFound -= 1;
      b.nMissing += 1;
    }
    ALPAKA_FN_HOST_ACC void recountHolesAndOverlaps(int s) const {
      ::mkfitdev::CandSlotsSoA::View sv = slots;
      ::mkfitdev::recountHolesAndOverlaps(sv[row(s)].book(),
                                          sv[row(s)].state().nSeedHits,
                                          [this, s](int k) -> const ::mkfitdev::HoTNode& { return node(s, k); });
    }
    ALPAKA_FN_HOST_ACC int nodeIndex(int s, int k) const { return node(s, k).index; }
    ALPAKA_FN_HOST_ACC int nodeLayer(int s, int k) const { return node(s, k).layer; }
    ALPAKA_FN_HOST_ACC int nodePrev(int s, int k) const { return node(s, k).prev; }
    // bkFitFitTracksV2p2: TrackerInfo::get_double_layers() and the module plane of a node's hit
    ALPAKA_FN_HOST_ACC int doubleLayerPartner(int layer) const { return in.layers[layer].doubleLayerPartner; }
    ALPAKA_FN_HOST_ACC const ::mkfitdev::EngineModule& nodeModule(int s, int k) const {
      const ::mkfitdev::HoTNode& hn = node(s, k);
      const int r = ::mkfitdev::pack::hitRow(in, hn.layer, hn.index);
      return in.modules[in.layers[hn.layer].moduleBegin + int(::mkfitdev::hitpack::detIDinLayer(in.packed[r]))];
    }

    template <idx_t N>
    ALPAKA_FN_HOST_ACC void loadHit(int s,
                                    int k,
                                    MPlexHS<N>& msErr,
                                    MPlexHV<N>& msPar,
                                    MPlexHV<N>& plNrm,
                                    MPlexHV<N>& plDir,
                                    MPlexHV<N>& plPnt,
                                    int n) const {
      const ::mkfitdev::HoTNode& hn = node(s, k);
      // shared loaders: row = engine hit row, then hit and module plane
      const int r = ::mkfitdev::pack::hitRow(in, hn.layer, hn.index);
      ::mkfitdev::pack::loadHit<N>(in, r, n, msErr, msPar);
      ::mkfitdev::pack::loadModulePlane<N>(in, hn.layer, r, n, plNrm, plDir, plPnt);
    }

    template <idx_t N>
    ALPAKA_FN_HOST_ACC void storeCand(
        int s, const MPlexLS<N>& err, const MPlexLV<N>& par, const MPlexQI<N>& chg, float chi2, int n) const {
      const int r = row(s);
      ::mkfitdev::CandSlotsSoA::View sv = slots;  // the IO object is const, the slots it points to are not
      ::mkfitdev::CandState& st = sv[r].state();
      err.copyOut(n, st.err);
      par.copyOut(n, st.par);
      st.charge = chg.constAt(n, 0, 0);
      bkFitScore(sv[r].book(), chi2, st);
    }
  };

  // ---- kernel: one thread per group of kNN candidates; v2p2 = bkFitFitTracksV2p2 (candidates of MkFinderV2p2) ----
  // rows (CPU backends): candidates in batch order, nullptr = row order; unused on GPU backends (one per thread)
  template <typename TIO, bool v2p2 = false>
  struct BkFitKernel {
    template <typename TAcc>
    ALPAKA_FN_ACC void operator()(TAcc const& acc,
                                  TIO io,
                                  int nCands,
                                  const int32_t* rows,
                                  PropagationFlags pflags,
                                  ::mkfitdev::bkfit::OutlierParams outl) const {
      constexpr int N = kNN;
      const int ngroups = (nCands + N - 1) / N;
      for (int g : cms::alpakatools::uniform_elements(acc, ngroups)) {
        int cand[N];
        int N_proc = 0;
        for (int n = 0; n < N; ++n) {
          const int k = g * N + n;
          const int c = (N > 1 && rows != nullptr && k < nCands) ? rows[k] : k;
          if (c >= 0 && c < nCands && io.active(c))
            cand[N_proc++] = c;
        }
        if (N_proc == 0)
          continue;
        for (int n = N_proc; n < N; ++n)
          cand[n] = cand[0];
        if constexpr (v2p2)
          bkFitFitTracksV2p2<N>(io, cand, N_proc, pflags, outl);
        else
          bkFitFitTracksProp2Plane<N>(io, cand, N_proc, pflags, outl);
      }
    }
  };

  // block size <= 128 for heavy kernels
  constexpr int kBkFitBlockSize = 64;

  template <typename TIO, bool v2p2 = false>
  inline void launchBkFit(Queue& queue,
                          TIO const& io,
                          int nCands,
                          const int32_t* rows,
                          PropagationFlags const& pflags,
                          ::mkfitdev::bkfit::OutlierParams const& outl = {}) {
    if (nCands <= 0)
      return;
    const int ngroups = (nCands + kNN - 1) / kNN;
    const int threads = cms::alpakatools::requires_single_thread_per_block_v<Acc1D> ? 1 : kBkFitBlockSize;
    const int blocks = cms::alpakatools::divide_up_by(ngroups, threads);
    auto workDiv = cms::alpakatools::make_workdiv<Acc1D>(blocks, threads);
    alpaka::exec<Acc1D>(queue, workDiv, BkFitKernel<TIO, v2p2>{}, io, nCands, rows, pflags, outl);
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev

#endif
