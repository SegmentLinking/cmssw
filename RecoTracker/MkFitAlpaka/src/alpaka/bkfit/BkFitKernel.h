#ifndef RecoTracker_MkFitAlpaka_src_alpaka_bkfit_BkFitKernel_h
#define RecoTracker_MkFitAlpaka_src_alpaka_bkfit_BkFitKernel_h

// Backward fit of the best candidate of every seed: MkBuilder::fit_cands for the candidates of MkFinderV2p2
// (backward_fit_to_pca = false as in the Phase-2 LST step) = MkFinder::bkFitInputTracks(EventOfCombCandidates&) +
// MkFinder::bkFitFitTracksV2p2 (BkFitV2p2.h), on the IO and the kernel of this file.
// Instantiated only in src/alpaka/BkFit.dev.cc; callers use BkFitLaunch.h.
//
// MkFitCore behaviour reproduced on purpose:
//   a) input errors scaled by 100 (m_Err[iC].scale(100.0f));
//   b) chi2 reset to 0 at input and re-accumulated over the backward-fit updates only (MkFinder.cc): the
//      forward chi2 is replaced by the backward-fit chi2, and the score is recomputed with it;
//   d) kalmanCheckChargeFlip after every update; the propagation fail flag is ignored.
// One Alpaka thread fits N = kNN candidates with the MkFitCore Matriplex loop (N = 1 on GPU, 8 on CPU); slots are
// independent, so the grouping does not change any result.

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
#include "RecoTracker/MkFitAlpaka/interface/alpaka/prop/KalmanUtilsMPlex.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/prop/PropagationMPlex.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev {

  // ---- the MkFitCore algorithm, generic over where candidates / nodes / hits come from ----
  // TIO provides (c = candidate id, k = node index in the candidate's pool):
  //   void loadCand(int c, MPlexLS<N>&, MPlexLV<N>&, MPlexQI<N>&, int n)   state of the best candidate into slot n
  //   int lastNode(int c)                                                   TrackCand::lastCcIndex()
  //   int nodeIndex(int c, int k), nodeLayer(int c, int k), nodePrev(int c, int k)
  //   void loadHit(int c, int k, MPlexHS<N>& msErr, MPlexHV<N>& msPar, MPlexHV<N>& plNrm, MPlexHV<N>& plDir,
  //                MPlexHV<N>& plPnt, int n)                                hit + module of node k into slot n
  //   void storeCand(int c, const MPlexLS<N>&, const MPlexLV<N>&, const MPlexQI<N>&, float chi2, int n)
  //                                                                         copy-out incl. score recomputation
  //   float candPt(int c)                                                   TrackCand::pT() of the INPUT state
  //   void markOutlier(int c, int k)                                        node k -> kHitMissIdx, nFound - 1,
  //                                                                         nMissing + 1
  //   void recountHolesAndOverlaps(int c)                                   TrackCand::recountHolesAndOverlaps()
  // (BkFitV2p2.h lists what bkFitFitTracksV2p2 needs in addition.)

  // TrackCand copy-out of the backward fit: chi2, then the score if chi2 is finite, with the post-backward-fit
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

  // ---- production IO: the candidate SoAs + the hit inputs ----
  // Candidate id = seed index s; the best candidate is slot (s, curBuf, 0) and its HoT chain lives in the seed's
  // pool (compactifyHitStorageForBestCand already applied). Seeds with nCands == 0 or an overflow bit are skipped.
  // Hits/modules: EngineHitInputs (interface/cands/CandEngineTypes.h), read with engineHitRow
  // (LayerOfHits::refHit(index); module = moduleBegin(layer) + detIDinLayer = module_info(detIDinLayer)).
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

  // ---- kernel: one thread per group of kNN candidates (bkFitFitTracksV2p2) ----
  // rows: CPU backends, the candidates in batch order (nullptr: row order; EngineBuffers::rowList: the pre-filter
  // survivors in consecutive batches, as MkFitCore); unused on GPU backends (one candidate per thread)
  template <typename TIO>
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
        bkFitFitTracksV2p2<N>(io, cand, N_proc, pflags, outl);
      }
    }
  };

  // block size <= 128 for heavy kernels
  constexpr int kBkFitBlockSize = 64;

  template <typename TIO>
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
    alpaka::exec<Acc1D>(queue, workDiv, BkFitKernel<TIO>{}, io, nCands, rows, pflags, outl);
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev

#endif
