#ifndef RecoTracker_MkFitAlpaka_src_alpaka_bkfit_BkFitKernel_h
#define RecoTracker_MkFitAlpaka_src_alpaka_bkfit_BkFitKernel_h

// MkBuilder::fit_cands on every seed's best MkFinderV2p2 candidate: bkFitInputTracks (m_Err[iC].scale(100.0f), chi2
// reset) + BkFitV2p2.h; instantiated only in src/alpaka/BkFit.dev.cc. Thread slots are independent.

#include <cstdint>
#include <cstdlib>

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/CandEngineTypes.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/CandTypes.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/CandsSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/HitSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/math/HitConstants.h"
#include "RecoTracker/MkFitAlpaka/interface/matriplex/MatriplexBackend.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/Packers.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/RowBatches.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/bkfit/BkFitTypes.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/bkfit/BkFitV2p2.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/prop/KalmanUtilsMPlex.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/prop/PropagationMPlex.h"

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

  // ---- production IO: candidate id = seed s, best candidate = slot (s, curBuf, 0) with its compactified HoT chain;
  // seeds with nCands == 0 or an overflow bit are skipped.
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

  // ---- kernel: the active candidates in batches of kNN, in row order as MkFitCore
  template <typename TIO>
  struct BkFitKernel {
    ALPAKA_FN_ACC void operator()(
        Acc1D const& acc, TIO io, int nCands, PropagationFlags pflags, ::mkfitdev::bkfit::OutlierParams outl) const {
      forRowBatches<kNN, 1>(
          cms::alpakatools::uniform_elements(acc, nCands),
          [&io](int32_t c) { return io.active(c) ? 0 : -1; },
          [&io, &pflags, &outl](const int (&cand)[kNN], int nBatch, int) {
            bkFitFitTracksV2p2<kNN>(io, cand, nBatch, pflags, outl);
          });
    }
  };

  template <typename TIO>
  inline void launchBkFit(Queue& queue,
                          TIO const& io,
                          int nCands,
                          PropagationFlags const& pflags,
                          ::mkfitdev::bkfit::OutlierParams const& outl = {}) {
    if (nCands <= 0)
      return;
    constexpr uint32_t kThreads = 64;
    alpaka::exec<Acc1D>(queue, rowBatchWorkDiv(nCands, kThreads), BkFitKernel<TIO>{}, io, nCands, pflags, outl);
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev

#endif
