// Kernels of the device LST input: see MkFitAlpakaLstInputKernels.h.
#include <cmath>
#include <cstring>

#include <Eigen/Core>  // before any SoA header (Eigen columns of TracksSoA)

#include <alpaka/alpaka.hpp>

#include "DataFormats/Math/interface/deltaPhi.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"

#include "RecoTracker/MkFitAlpaka/interface/math/PcaToBeamLine.h"
#include "RecoTracker/MkFitAlpaka/interface/seeds/LstSuperbin.h"

#include "MkFitAlpakaLstInputKernels.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::lstin {

  using namespace cms::alpakatools;
  using ::mkfitdev::lstin::kMaxTrackHits;
  using ::mkfitdev::lstin::kNoKey;
  using ::mkfitdev::lstin::kPLSHits;
  using ::mkfitdev::lstin::kScanChunk;

  namespace {
    // hit i of nh of a pLS: the stored slots (the first kPLSHits - 1 hits and the last one) and hitDetBits (bit i for
    // the first hits, the last bit is the last hit)
    ALPAKA_FN_ACC ALPAKA_FN_INLINE void storeHit(uint32_t i,
                                                 uint32_t nh,
                                                 uint32_t nToBits,
                                                 uint32_t k,
                                                 bool ot,
                                                 uint32_t (&key)[kPLSHits],
                                                 bool (&isOT)[kPLSHits],
                                                 uint8_t& bits) {
      const int slot = i + 1 < kPLSHits ? int(i) : (i + 1 == nh ? kPLSHits - 1 : -1);
      if (slot >= 0) {
        key[slot] = k;
        isOT[slot] = ot;
      }
      if (i + 1 < nToBits)
        bits |= uint8_t(ot) << i;
      if (i + 1 == nh)
        bits |= uint8_t(ot) << (nToBits - 1);
    }

    // the pLS of one pixel seed from its device creator state `fit` (status kPixOk): the LSTInputProducer quantities of
    // the host seed and its pseudo-hits. nh: the seed's hits; key / isOT: the stored hits (the first three and the last
    // one, kNoKey: none); bits: hitDetBits. Below the pT cut pls is left as it is (pass 0).
    ALPAKA_FN_ACC ALPAKA_FN_INLINE void plsFromKF(Acc1D const& acc,
                                                  ::mkfitdev::lstseeds::PixSeedOut const& fit,
                                                  Params const& p,
                                                  uint32_t nh,
                                                  uint8_t bits,
                                                  uint32_t const (&key)[kPLSHits],
                                                  bool const (&isOT)[kPLSHits],
                                                  uint32_t const* otDetId,
                                                  uint16_t const* otClust,
                                                  int32_t seedIdx,
                                                  PLS& pls) {
      // the LSTInputProducer quantities of the host seed from the device creator: the state on the last hit
      // (r3LH, p3LH, charge) and its state at the beam-line PCA (p3PCA, dxy, dz, ptErr, etaErr)
      int q = fit.charge;
      const float lx = fit.par[0], ly = fit.par[1], lz = fit.par[2];
      const float iptL = fit.par[3], phL = fit.par[4], thL = fit.par[5];
      const float pxL = std::cos(phL) / iptL;
      const float pyL = std::sin(phL) / iptL;
      const float pzL = std::cos(thL) / std::sin(thL) / iptL;
      float px0 = 0.f, py0 = 0.f, pz0 = 0.f, dxy = 0.f, dz = 0.f;
      const bool pcaOk = fit.pcaStatus == 0;
      if (pcaOk) {
        px0 = fit.pcaPx;
        py0 = fit.pcaPy;
        pz0 = fit.pcaPz;
        const float ptP = std::sqrt(px0 * px0 + py0 * py0);
        dxy = (-(fit.pcaX - p.bsx) * py0 + (fit.pcaY - p.bsy) * px0) / ptP;
        dz = (fit.pcaZ - p.bsz) - ((fit.pcaX - p.bsx) * px0 + (fit.pcaY - p.bsy) * py0) / ptP * (pz0 / ptP);
      } else {  // the host: an invalid PCA state gives zero PCA fields and errors, charge 0 (kept)
        q = 0;
      }
      const float ptIn = std::sqrt(pxL * pxL + pyL * pyL);
      const float ptErr = pcaOk ? fit.ptErr : 0.f;
      const float etaErr = pcaOk ? fit.etaErr : 0.f;

      if (!(ptIn > p.ptCut - 2 * ptErr))
        return;
      const float phiL = std::atan2(pyL, pxL);
      // ROOT::Math::VectorUtil::DeltaPhi(p3LH, r3LH)
      const float dPhi = reco::deltaPhi(std::atan2(ly, lx), phiL);
      int8_t pixtype;
      if (ptIn >= 2.0f)
        pixtype = ::lst::PixelType::kHighPt;
      else if (ptIn >= (p.ptCut - 2 * ptErr) and ptIn < 2.0f)
        pixtype = dPhi >= 0 ? ::lst::PixelType::kLowPtPosCurv : ::lst::PixelType::kLowPtNegCurv;
      else
        return;

      // ::lst::calculateR3FromPCA
      const float ptP = std::sqrt(px0 * px0 + py0 * py0);
      const float pP = std::sqrt(px0 * px0 + py0 * py0 + pz0 * pz0);
      const float vz = dz * ptP * ptP / pP / pP;
      const float vx = -dxy * py0 / ptP - px0 / pP * pz0 / pP * dz;
      const float vy = dxy * px0 / ptP - py0 / pP * pz0 / pP * dz;
      const float etaP = ptP > 0.f ? alpaka::math::asinh(acc, pz0 / ptP) : 0.f;  // ROOT's eta of a null vector
      const float phiP = std::atan2(py0, px0);

      pls.pass = 1;
      pls.seedIdx = seedIdx;
      pls.charge = q;
      pls.nHits = nh;
      pls.nToSoA = nh < uint32_t(kPLSHits) ? nh : kPLSHits;
      pls.hitDetBits = bits;
      pls.isQuad = nh > 3;
      pls.pixelType = pixtype;
      pls.ptIn = ptIn;
      pls.ptErr = ptErr;
      pls.px = pxL;
      pls.py = pyL;
      pls.pz = pzL;
      pls.etaErr = etaErr;
      pls.eta = alpaka::math::asinh(acc, pzL / ptIn);
      pls.phi = phiL;
      pls.deltaPhi = dPhi;
      // pseudo-hits as ::lst::prepareInput
      pls.x[0] = vx;
      pls.y[0] = vy;
      pls.z[0] = vz;
      pls.x[1] = ptP;
      pls.y[1] = etaP;
      pls.z[1] = phiP;
      pls.x[2] = lx;
      pls.y[2] = ly;
      pls.z[2] = lz;
      for (int s = 3; s < kPLSHits; ++s) {
        pls.x[s] = lx;
        pls.y[s] = dxy;
        pls.z[s] = dz;
      }
      // detid / cluster size of the stored hits (the last stored slot holds the last hit)
      for (int s = 0; s < kPLSHits; ++s) {
        const uint32_t k = key[s];
        const bool ot = isOT[s];
        pls.detid[s] = ot ? (k != kNoKey ? otDetId[k] : 0u) : ::lst::kPixelModuleId;
        pls.clust[s] = ot ? (k != kNoKey ? otClust[k] : uint16_t(0)) : uint16_t(1);
        pls.idx[s] = key[s];
      }
      pls.superbin = ::mkfitdev::lstin::lstSuperbin(etaP, phiP, dz);
    }

    struct KernelPLSCompute {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    ::reco::TrackBlocksConstView tracks,
                                    uint32_t maxTracks,
                                    uint32_t const* pixKey,
                                    uint32_t const* otKey,
                                    uint32_t const* otDetId,
                                    uint16_t const* otClust,
                                    int32_t const* seedOfTrack,
                                    Params p,
                                    PLS* scratch,
                                    uint32_t* counts,
                                    ::mkfitdev::lstseeds::PixSeedOut const* kf) const {
        auto const tk = tracks.tracks();
        auto const th = tracks.trackHits();
        const int nT = tk.nTracks();
        for (uint32_t t : uniform_elements(acc, maxTracks)) {
          PLS& pls = scratch[t];
          pls.pass = 0;
          pls.nToSoA = 0;
          if (int(t) >= nT)
            continue;
          if (static_cast<int>(tk[t].quality()) < p.minQuality)
            continue;
          const int32_t seedIdx = seedOfTrack[t];  // only tracks with an edm pixel track (the converter needs it)
          if (seedIdx < 0)
            continue;
          const uint32_t start = t == 0 ? 0 : tk[t - 1].hitOffsets();
          const uint32_t end = tk[t].hitOffsets();
          const uint32_t nh = end - start;
          if (nh > uint32_t(kMaxTrackHits) || nh < 3) {
            alpaka::atomicAdd(acc, &counts[::mkfitdev::lstin::kCountBadHitCount], 1u, alpaka::hierarchy::Blocks{});
            continue;
          }
          const auto st = tk[t].state();
          const float phi0 = st(0), tip = st(1), qpt = st(2), cot = st(3), zip = st(4);
          if (!(std::isfinite(phi0) && std::isfinite(tip) && std::isfinite(qpt) && std::isfinite(cot) &&
                std::isfinite(zip) && qpt != 0.f)) {
            alpaka::atomicAdd(acc, &counts[::mkfitdev::lstin::kCountNotFinite], 1u, alpaka::hierarchy::Blocks{});
            continue;
          }
          // the device creator decides: a failure gives no pLS (the host seeding: no seed, no pLS)
          ::mkfitdev::lstseeds::PixSeedOut const& fit = kf[t];
          if (fit.status != ::mkfitdev::lstseeds::kPixOk)
            continue;

          // hit keys in Patatrack order of the stored slots: the first three hits and the last one
          uint32_t key[kPLSHits];
          bool isOT[kPLSHits];
          for (int s = 0; s < kPLSHits; ++s) {
            key[s] = kNoKey;
            isOT[s] = false;
          }
          uint8_t bits = 0;
          const uint32_t nToBits = nh < ::lst::kMaxPLSHitBitsInHitsSoA ? nh : ::lst::kMaxPLSHitBitsInHitsSoA;
          for (uint32_t i = 0; i < nh; ++i) {
            const uint32_t id = th[start + i].id();
            const bool ot = id >= p.nPixelSoA;
            uint32_t k = kNoKey;
            if (!ot)
              k = id < p.nPixKeys ? pixKey[id] : kNoKey;
            else
              k = (id - p.nPixelSoA) < p.nOTSoA ? otKey[id - p.nPixelSoA] : kNoKey;
            if (k == kNoKey)
              alpaka::atomicAdd(acc, &counts[::mkfitdev::lstin::kCountNoLegacyKey], 1u, alpaka::hierarchy::Blocks{});
            storeHit(i, nh, nToBits, k, ot, key, isOT, bits);
          }

          plsFromKF(acc, fit, p, nh, bits, key, isOT, otDetId, otClust, seedIdx, pls);
        }
      }
    };

    // the fitPixelSeeds inputs per SoA track
    struct KernelPixSeedIn {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    ::reco::TrackBlocksConstView tracks,
                                    uint32_t maxTracks,
                                    uint32_t const* pixKey,
                                    uint32_t const* otKey,
                                    int32_t const* seedOfTrack,
                                    Params p,
                                    ::mkfitdev::HitSoAConstView mk,
                                    ::mkfitdev::lstseeds::PixSeedIn* out,
                                    uint32_t* counts) const {
        constexpr int kMax = ::mkfitdev::lstseeds::kMaxPixSeedHits;
        auto const tk = tracks.tracks();
        auto const th = tracks.trackHits();
        const int nT = tk.nTracks();
        const uint32_t nPixel = mk.nPixel();
        const uint32_t nRows = mk.metadata().size();
        for (uint32_t t : uniform_elements(acc, maxTracks)) {
          ::mkfitdev::lstseeds::PixSeedIn& in = out[t];
          in.nh = 0;
          if (int(t) >= nT || static_cast<int>(tk[t].quality()) < p.minQuality || seedOfTrack[t] < 0)
            continue;
          const uint32_t start = t == 0 ? 0 : tk[t - 1].hitOffsets();
          const uint32_t nh = tk[t].hitOffsets() - start;
          if (nh < 3 || nh > uint32_t(kMaxTrackHits))
            continue;  // no pLS anyway (KernelPLSCompute)
          if (nh > uint32_t(kMax)) {
            alpaka::atomicAdd(acc, &counts[::mkfitdev::lstin::kCountTooManyHits], 1u, alpaka::hierarchy::Blocks{});
            in.nh = 1;  // too few hits to fit: status kPixNotFitted, no pLS
            continue;
          }
          float r2[kMax];
          bool bad = false;
          for (uint32_t i = 0; i < nh; ++i) {
            const uint32_t id = th[start + i].id();
            const bool ot = id >= p.nPixelSoA;
            uint32_t k = kNoKey;
            if (!ot)
              k = id < p.nPixKeys ? pixKey[id] : kNoKey;
            else
              k = (id - p.nPixelSoA) < p.nOTSoA ? otKey[id - p.nPixelSoA] : kNoKey;
            const uint32_t row = k == kNoKey ? nRows : (ot ? nPixel : 0u) + k;
            if (row >= nRows || mk[row].layer() < 0) {
              const int c = row >= nRows ? ::mkfitdev::lstin::kCountNoRow : ::mkfitdev::lstin::kCountNoLayer;
              alpaka::atomicAdd(acc, &counts[c], 1u, alpaka::hierarchy::Blocks{});
              bad = true;
              break;
            }
            // HitLessByRadius: stable insertion of this hit among the previous ones of the same track
            const float x = mk[row].x(), y = mk[row].y();
            const float rr = x * x + y * y;
            int j = int(i);
            while (j > 0 && r2[j - 1] > rr) {
              r2[j] = r2[j - 1];
              in.hot[j] = in.hot[j - 1];
              --j;
            }
            r2[j] = rr;
            in.hot[j].index = int(k);
            in.hot[j].layer = mk[row].layer();
          }
          if (bad) {
            in.nh = 1;
            continue;
          }
          // GlobalTrackingRegion(proto pT, proto vertex): the reco::Track of PixelTrackProducerFromSoAAlpaka carries
          // Patatrack's perigee point (beam-spot frame) and pT
          const auto st = tk[t].state();
          const float phi0 = st(0), tip = st(1), qpt = st(2);
          in.vx = p.bsx + tip * std::sin(phi0);
          in.vy = p.bsy - tip * std::cos(phi0);
          in.ptMin = 1.f / std::abs(qpt);
          in.nh = int32_t(nh);
        }
      }
    };

    struct KernelPixSeedStates {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    ::mkfitdev::TrackSoAView states,
                                    int32_t nStates,
                                    uint32_t maxTracks,
                                    int32_t const* seedOfTrack,
                                    ::mkfitdev::lstseeds::PixSeedOut const* kf,
                                    ::mkfitdev::lstseeds::PixSeedIn const* in) const {
        if (once_per_grid(acc))
          states.nTracks() = nStates;  // the pixel-track count (the seed hand-off's pixelSeedIndex range)
        for (uint32_t t : uniform_elements(acc, maxTracks)) {
          const int32_t e = seedOfTrack[t];
          if (e < 0 || e >= nStates)
            continue;
          if (in[t].nh >= 2) {
            // the seed hand-off: the pixel seed hits (radius order) of every listed track, whatever its fit status
            const int nh = in[t].nh < ::mkfitdev::kMaxTrkHits ? in[t].nh : ::mkfitdev::kMaxTrkHits;
            for (int k = 0; k < nh; ++k)
              states[e].hits().hot[k] = in[t].hot[k];
            states[e].nTotalHits() = static_cast<int16_t>(nh);
          }
          if (kf[t].status != ::mkfitdev::lstseeds::kPixOk)
            continue;
          for (int k = 0; k < 6; ++k)
            states[e].params().v[k] = kf[t].par[k];
          for (int k = 0; k < 21; ++k)
            states[e].errors().v[k] = kf[t].err[k];
          states[e].charge() = static_cast<int16_t>(kf[t].charge);
        }
      }
    };

    // generic pixel seeds (seed rows: TrackSoA, row = seed index): the state on the last hit as the creator's output
    // (charge 0 or a non-finite state: no seed; pcaPixelSeeds adds the beam-line PCA); with plsStates (nPls rows) the
    // state of row e there instead where its charge is not 0 (the state the pLS starts from, e.g. at the last pixel hit)
    struct KernelSeedRowsToKF {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    ::mkfitdev::TrackSoAConstView seeds,
                                    uint32_t n,
                                    ::mkfitdev::TrackSoAConstView plsStates,
                                    uint32_t nPls,
                                    ::mkfitdev::lstseeds::PixSeedOut* out) const {
        for (uint32_t e : uniform_elements(acc, n)) {
          ::mkfitdev::lstseeds::PixSeedOut& o = out[e];
          o.pcaStatus = ::mkfitdev::pca::kPcaFailed;
          bool ok = seeds[e].charge() != 0;
          const bool own = !(ok && e < nPls && plsStates[e].charge() != 0);
          auto const st = own ? seeds[e] : plsStates[e];
          for (int k = 0; k < 6; ++k) {
            o.par[k] = st.params().v[k];
            ok = ok && std::isfinite(o.par[k]);
          }
          for (int k = 0; k < 21; ++k) {
            o.err[k] = st.errors().v[k];
            ok = ok && std::isfinite(o.err[k]);
          }
          o.charge = st.charge();
          o.status = ok ? ::mkfitdev::lstseeds::kPixOk : ::mkfitdev::lstseeds::kPixNotFitted;
        }
      }
    };

    // generic pixel seeds: the pLS of every seed row (the counterpart of KernelPLSCompute); a hit is an outer-tracker hit
    // when its mkFit layer is not a pixel layer, its index is the cluster key (the LST hit index); seedIdx = the row
    struct KernelPLSFromSeedRows {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    ::mkfitdev::TrackSoAConstView seeds,
                                    ::mkfitdev::LayerInfoSoA::ConstView layers,
                                    uint32_t n,
                                    ::mkfitdev::lstseeds::PixSeedOut const* kf,
                                    uint32_t const* otDetId,
                                    uint16_t const* otClust,
                                    Params p,
                                    PLS* scratch,
                                    uint32_t* counts) const {
        for (uint32_t e : uniform_elements(acc, n)) {
          PLS& pls = scratch[e];
          pls.pass = 0;
          pls.nToSoA = 0;
          const int nTot = seeds[e].nTotalHits();
          if (seeds[e].charge() == 0 && nTot == 0)
            continue;  // not a seed
          uint32_t nh = 0;
          for (int h = 0; h < nTot; ++h)
            nh += seeds[e].hits().hot[h].index >= 0;
          if (nh > uint32_t(kMaxTrackHits) || nh < 3) {
            alpaka::atomicAdd(acc, &counts[::mkfitdev::lstin::kCountBadHitCount], 1u, alpaka::hierarchy::Blocks{});
            continue;
          }
          if (kf[e].status != ::mkfitdev::lstseeds::kPixOk) {
            alpaka::atomicAdd(acc, &counts[::mkfitdev::lstin::kCountNotFinite], 1u, alpaka::hierarchy::Blocks{});
            continue;
          }
          uint32_t key[kPLSHits];
          bool isOT[kPLSHits];
          for (int s = 0; s < kPLSHits; ++s) {
            key[s] = kNoKey;
            isOT[s] = false;
          }
          uint8_t bits = 0;
          const uint32_t nToBits = nh < ::lst::kMaxPLSHitBitsInHitsSoA ? nh : ::lst::kMaxPLSHitBitsInHitsSoA;
          uint32_t i = 0;
          for (int h = 0; h < nTot; ++h) {
            const auto hot = seeds[e].hits().hot[h];
            if (hot.index < 0)
              continue;
            storeHit(i++, nh, nToBits, uint32_t(hot.index), !layers[hot.layer].is_pixel(), key, isOT, bits);
          }
          plsFromKF(acc, kf[e], p, nh, bits, key, isOT, otDetId, otClust, int32_t(e), pls);
        }
      }
    };

    // scan: per chunk of kScanChunk tracks the pLS and pseudo-hit counts, a serial scan over chunks, then per-track offsets
    struct KernelChunkCount {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    PLS const* scratch,
                                    uint32_t maxTracks,
                                    uint32_t nChunks,
                                    uint32_t* chunkP,
                                    uint32_t* chunkH) const {
        for (uint32_t c : uniform_elements(acc, nChunks)) {
          uint32_t nPLS = 0, nHitsIT = 0;
          const uint32_t e = (c + 1) * kScanChunk < maxTracks ? (c + 1) * kScanChunk : maxTracks;
          for (uint32_t t = c * kScanChunk; t < e; ++t)
            if (scratch[t].pass) {
              ++nPLS;
              nHitsIT += scratch[t].nToSoA;
            }
          chunkP[c] = nPLS;
          chunkH[c] = nHitsIT;
        }
      }
    };

    struct KernelChunkScan {
      ALPAKA_FN_ACC void operator()(
          Acc1D const& acc, uint32_t nChunks, uint32_t* chunkP, uint32_t* chunkH, uint32_t* counts) const {
        if (once_per_grid(acc)) {
          uint32_t sumPLS = 0, sumHits = 0;
          for (uint32_t c = 0; c < nChunks; ++c) {
            const uint32_t chunkPLS = chunkP[c], chunkHits = chunkH[c];
            chunkP[c] = sumPLS;
            chunkH[c] = sumHits;
            sumPLS += chunkPLS;
            sumHits += chunkHits;
          }
          counts[::mkfitdev::lstin::kCountPLS] = sumPLS;
          counts[::mkfitdev::lstin::kCountHitsIT] = sumHits;
        }
      }
    };

    struct KernelChunkOffsets {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    PLS const* scratch,
                                    uint32_t maxTracks,
                                    uint32_t nChunks,
                                    uint32_t const* chunkP,
                                    uint32_t const* chunkH,
                                    uint32_t* pIdx,
                                    uint32_t* hOff) const {
        for (uint32_t c : uniform_elements(acc, nChunks)) {
          uint32_t nPLS = chunkP[c], nHitsIT = chunkH[c];
          const uint32_t e = (c + 1) * kScanChunk < maxTracks ? (c + 1) * kScanChunk : maxTracks;
          for (uint32_t t = c * kScanChunk; t < e; ++t) {
            pIdx[t] = nPLS;
            hOff[t] = nHitsIT;
            if (scratch[t].pass) {
              ++nPLS;
              nHitsIT += scratch[t].nToSoA;
            }
          }
        }
      }
    };

    // OT hits from the device OT rechit SoA (row = cluster key = legacy rechit index)
    struct KernelFillOTSoA {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    ::lst::LSTInputView out,
                                    ::mkfitdev::OTRecHitSoA::ConstView ot,
                                    uint32_t nOT) const {
        auto hits = out.hits();
        if (once_per_grid(acc))
          hits.nHitsOT() = nOT;
        for (uint32_t i : uniform_elements(acc, nOT)) {
          hits[i].xs() = ot[i].gx();
          hits[i].ys() = ot[i].gy();
          hits[i].zs() = ot[i].gz();
          hits[i].detid() = ot[i].detId();
          hits[i].clustsize() = ot[i].clustSize();
        }
      }
    };

    struct KernelFillPLS {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    ::lst::LSTInputView out,
                                    uint32_t maxTracks,
                                    uint32_t nPLSCap,
                                    uint32_t nOT,
                                    PLS const* scratch,
                                    uint32_t const* pIdx,
                                    uint32_t const* hOff) const {
        auto hits = out.hits();
        auto ps = out.pixelSeeds();
        for (uint32_t t : uniform_elements(acc, maxTracks)) {
          PLS const& pls = scratch[t];
          if (!pls.pass)
            continue;
          const uint32_t h0 = nOT + hOff[t];
          for (uint32_t s = 0; s < pls.nToSoA; ++s) {
            hits[h0 + s].xs() = pls.x[s];
            hits[h0 + s].ys() = pls.y[s];
            hits[h0 + s].zs() = pls.z[s];
            hits[h0 + s].detid() = pls.detid[s];
            hits[h0 + s].clustsize() = pls.clust[s];
            // the stored hit keys (the first hits and the last one): pLS rows only
            out.hitsIT()[hOff[t] + s].idxs() = pls.idx[s];
          }
          const uint32_t r = pIdx[t];
          if (r >= nPLSCap)
            continue;
          ps[r].firstHit() = h0;
          ps[r].nHits() = pls.nHits;
          ps[r].hitDetBits() = pls.hitDetBits;
          ps[r].deltaPhi() = pls.deltaPhi;
          ps[r].seedIdx() = pls.seedIdx;
          ps[r].charge() = pls.charge;
          ps[r].superbin() = pls.superbin;
          ps[r].pixelType() = static_cast<::lst::PixelType>(pls.pixelType);
          ps[r].isQuad() = pls.isQuad;
          ps[r].ptIn() = pls.ptIn;
          ps[r].ptErr() = pls.ptErr;
          ps[r].px() = pls.px;
          ps[r].py() = pls.py;
          ps[r].pz() = pls.pz;
          ps[r].etaErr() = pls.etaErr;
          ps[r].eta() = pls.eta;
          ps[r].phi() = pls.phi;
        }
      }
    };
  }  // namespace

  namespace {
    // pLS index and pseudo-hit offset per scratch row: per chunk of kScanChunk rows the pLS and pseudo-hit counts, a
    // serial scan over the chunks, then the per-row offsets
    void scanPLS(Queue& queue, uint32_t maxTracks, PLS* scratch, uint32_t* pIdx, uint32_t* hOff, uint32_t* counts) {
      const uint32_t nChunks = divide_up_by(maxTracks, kScanChunk);
      // chunk sums: counts[kNCounts .. kNCounts + 2 nChunks) (the producer sizes the counts buffer)
      uint32_t* chunkP = counts + ::mkfitdev::lstin::kNCounts;
      uint32_t* chunkH = chunkP + nChunks;
      alpaka::exec<Acc1D>(queue,
                          make_workdiv<Acc1D>(divide_up_by(nChunks, 64u), 64u),
                          KernelChunkCount{},
                          scratch,
                          maxTracks,
                          nChunks,
                          chunkP,
                          chunkH);
      alpaka::exec<Acc1D>(queue, make_workdiv<Acc1D>(1, 1), KernelChunkScan{}, nChunks, chunkP, chunkH, counts);
      alpaka::exec<Acc1D>(queue,
                          make_workdiv<Acc1D>(divide_up_by(nChunks, 64u), 64u),
                          KernelChunkOffsets{},
                          scratch,
                          maxTracks,
                          nChunks,
                          chunkP,
                          chunkH,
                          pIdx,
                          hOff);
    }
  }  // namespace

  void launchPLS(Queue& queue,
                 ::reco::TrackBlocksConstView tracks,
                 uint32_t maxTracks,
                 uint32_t const* pixKey,
                 uint32_t const* otKey,
                 uint32_t const* otDetId,
                 uint16_t const* otClust,
                 int32_t const* seedOfTrack,
                 Params p,
                 PLS* scratch,
                 uint32_t* pIdx,
                 uint32_t* hOff,
                 uint32_t* counts,
                 ::mkfitdev::lstseeds::PixSeedOut const* kf) {
    if (maxTracks == 0)
      return;
    constexpr uint32_t kBlock = 128;
    alpaka::exec<Acc1D>(queue,
                        make_workdiv<Acc1D>(divide_up_by(maxTracks, kBlock), kBlock),
                        KernelPLSCompute{},
                        tracks,
                        maxTracks,
                        pixKey,
                        otKey,
                        otDetId,
                        otClust,
                        seedOfTrack,
                        p,
                        scratch,
                        counts,
                        kf);
    scanPLS(queue, maxTracks, scratch, pIdx, hOff, counts);
  }

  void launchPixSeedStates(Queue& queue,
                           ::mkfitdev::TrackSoAView states,
                           int32_t nStates,
                           uint32_t maxTracks,
                           int32_t const* seedOfTrack,
                           ::mkfitdev::lstseeds::PixSeedOut const* kf,
                           ::mkfitdev::lstseeds::PixSeedIn const* in) {
    constexpr uint32_t kBlock = 128;
    alpaka::exec<Acc1D>(queue,
                        make_workdiv<Acc1D>(divide_up_by(maxTracks > 0 ? maxTracks : 1u, kBlock), kBlock),
                        KernelPixSeedStates{},
                        states,
                        nStates,
                        maxTracks,
                        seedOfTrack,
                        kf,
                        in);
  }

  void launchPixSeedIn(Queue& queue,
                       ::reco::TrackBlocksConstView tracks,
                       uint32_t maxTracks,
                       uint32_t const* pixKey,
                       uint32_t const* otKey,
                       int32_t const* seedOfTrack,
                       Params p,
                       ::mkfitdev::HitSoAConstView mkHits,
                       ::mkfitdev::lstseeds::PixSeedIn* out,
                       uint32_t* counts) {
    if (maxTracks == 0)
      return;
    constexpr uint32_t kBlock = 128;
    alpaka::exec<Acc1D>(queue,
                        make_workdiv<Acc1D>(divide_up_by(maxTracks, kBlock), kBlock),
                        KernelPixSeedIn{},
                        tracks,
                        maxTracks,
                        pixKey,
                        otKey,
                        seedOfTrack,
                        p,
                        mkHits,
                        out,
                        counts);
  }

  void launchFillSoA(Queue& queue,
                     ::lst::LSTInputView out,
                     uint32_t maxTracks,
                     uint32_t nPLSCap,
                     ::mkfitdev::OTRecHitSoA::ConstView ot,
                     Params p,
                     PLS const* scratch,
                     uint32_t const* pIdx,
                     uint32_t const* hOff) {
    constexpr uint32_t kBlock = 128;
    const uint32_t nOT = p.nOT;
    alpaka::exec<Acc1D>(
        queue, make_workdiv<Acc1D>(divide_up_by(nOT > 0 ? nOT : 1u, kBlock), kBlock), KernelFillOTSoA{}, out, ot, nOT);
    if (maxTracks > 0)
      alpaka::exec<Acc1D>(queue,
                          make_workdiv<Acc1D>(divide_up_by(maxTracks, kBlock), kBlock),
                          KernelFillPLS{},
                          out,
                          maxTracks,
                          nPLSCap,
                          nOT,
                          scratch,
                          pIdx,
                          hOff);
  }

  void launchPLSFromSeedRows(Queue& queue,
                             ::mkfitdev::TrackSoAConstView seeds,
                             ::mkfitdev::TrackSoAConstView plsStates,
                             uint32_t nPls,
                             ::mkfitdev::LayerInfoSoA::ConstView layers,
                             uint32_t n,
                             uint32_t const* otDetId,
                             uint16_t const* otClust,
                             Params p,
                             ::mkfitdev::lstseeds::PixSeedBeam const& beam,
                             ::mkfitdev::lstseeds::PixSeedOut* kf,
                             PLS* scratch,
                             uint32_t* pIdx,
                             uint32_t* hOff,
                             uint32_t* counts) {
    if (n == 0)
      return;
    constexpr uint32_t kBlock = 128;
    alpaka::exec<Acc1D>(queue,
                        make_workdiv<Acc1D>(divide_up_by(n, kBlock), kBlock),
                        KernelSeedRowsToKF{},
                        seeds,
                        n,
                        plsStates,
                        nPls,
                        kf);
    ::ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::lstseeds::pcaPixelSeeds(queue, kf, int32_t(n), beam);
    alpaka::exec<Acc1D>(queue,
                        make_workdiv<Acc1D>(divide_up_by(n, kBlock), kBlock),
                        KernelPLSFromSeedRows{},
                        seeds,
                        layers,
                        n,
                        kf,
                        otDetId,
                        otClust,
                        p,
                        scratch,
                        counts);
    scanPLS(queue, n, scratch, pIdx, hOff, counts);
  }

  namespace {
    // PixelTrackProducerFromSoAAlpaka's selection of SoA track t (the tracks it converts with minNumberOfHits <= 3,
    // minNumberOfPixelHits 0): quality >= minQuality and a finite converted track (its check: chi2 * ndof and the
    // momentum, i.e. phi, q/pT != 0 and cot(theta); the positions tip / zip do not enter it)
    template <typename TTk>
    ALPAKA_FN_ACC ALPAKA_FN_INLINE bool legacyPixelTrack(TTk const& tk, uint32_t t, int minQuality) {
      if (static_cast<int>(tk[t].quality()) < minQuality)
        return false;
      const auto st = tk[t].state();
      const float phi0 = st(0), qpt = st(2), cot = st(3);
      return std::isfinite(tk[t].chi2()) && std::isfinite(phi0) && std::isfinite(qpt) && qpt != 0.f &&
             std::isfinite(cot);
    }

    // the legacy numbering is the rank in descending pT (the SoA pt column): a histogram on the pT bits (bucket order =
    // pT order), the bucket offsets, then the exact rank inside the bucket (ties by SoA index)
    constexpr uint32_t kPtBucketBits = 14;
    constexpr uint32_t kPtBuckets = 1u << kPtBucketBits;  // 1024 per octave, pT 0.25 .. 16384 GeV (clamped outside)
    constexpr uint32_t kPtBucketChunk = 256;
    constexpr uint32_t kPtBucketChunks = kPtBuckets / kPtBucketChunk;
    ALPAKA_FN_ACC ALPAKA_FN_INLINE uint32_t ptBucketDesc(float pt) {
      // positive floats order as their bits; NaN / non-positive into the lowest-pT bucket
      constexpr uint32_t kBase = 0x3e800000u;  // 0.25f
      uint32_t bits;
      memcpy(&bits, &pt, sizeof(bits));
      uint32_t b = 0;
      if (pt > 0.f && bits > kBase)
        b = (bits - kBase) >> (23 - 10);
      b = b < kPtBuckets ? b : kPtBuckets - 1;
      return kPtBuckets - 1 - b;
    }

    struct KernelPixelTrackCount {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    ::reco::TrackBlocksConstView tracks,
                                    uint32_t capacity,
                                    int minQuality,
                                    uint32_t* counts) const {
        auto const tk = tracks.tracks();
        const uint32_t nT = uint32_t(tk.nTracks()) < capacity ? uint32_t(tk.nTracks()) : capacity;
        if (once_per_grid(acc))
          counts[0] = nT;
        for (uint32_t t : uniform_elements(acc, nT))
          if (legacyPixelTrack(tk, t, minQuality))
            alpaka::atomicAdd(acc, &counts[1], 1u, alpaka::hierarchy::Blocks{});
      }
    };

    struct KernelPtBucketCount {
      ALPAKA_FN_ACC void operator()(
          Acc1D const& acc, ::reco::TrackBlocksConstView tracks, uint32_t nT, int minQuality, uint32_t* cnt) const {
        auto const tk = tracks.tracks();
        for (uint32_t t : uniform_elements(acc, nT))
          if (legacyPixelTrack(tk, t, minQuality))
            alpaka::atomicAdd(acc, &cnt[ptBucketDesc(tk[t].pt())], 1u, alpaka::hierarchy::Blocks{});
      }
    };

    // bucket offsets: per chunk the sum, a serial scan over the chunks (and the total), per bucket the offset
    struct KernelPtBucketChunkSum {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc, uint32_t const* cnt, uint32_t* chunk) const {
        for (uint32_t c : uniform_elements(acc, kPtBucketChunks)) {
          uint32_t n = 0;
          for (uint32_t b = c * kPtBucketChunk; b < (c + 1) * kPtBucketChunk; ++b)
            n += cnt[b];
          chunk[c] = n;
        }
      }
    };
    struct KernelPtBucketChunkScan {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc, uint32_t* chunk, uint32_t* total) const {
        if (once_per_grid(acc)) {
          uint32_t run = 0;
          for (uint32_t c = 0; c < kPtBucketChunks; ++c) {
            const uint32_t n = chunk[c];
            chunk[c] = run;
            run += n;
          }
          *total = run;
        }
      }
    };
    struct KernelPtBucketOffsets {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc, uint32_t const* cnt, uint32_t const* chunk, uint32_t* off) const {
        for (uint32_t c : uniform_elements(acc, kPtBucketChunks)) {
          uint32_t run = chunk[c];
          for (uint32_t b = c * kPtBucketChunk; b < (c + 1) * kPtBucketChunk; ++b) {
            off[b] = run;
            run += cnt[b];
          }
        }
      }
    };
    struct KernelPtBucketFill {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    ::reco::TrackBlocksConstView tracks,
                                    uint32_t nT,
                                    int minQuality,
                                    uint32_t const* off,
                                    uint32_t* fill,
                                    int32_t* list) const {
        auto const tk = tracks.tracks();
        for (uint32_t t : uniform_elements(acc, nT)) {
          if (!legacyPixelTrack(tk, t, minQuality))
            continue;
          const uint32_t b = ptBucketDesc(tk[t].pt());
          list[off[b] + alpaka::atomicAdd(acc, &fill[b], 1u, alpaka::hierarchy::Blocks{})] = int32_t(t);
        }
      }
    };
    struct KernelPtRank {
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    ::reco::TrackBlocksConstView tracks,
                                    uint32_t nT,
                                    int minQuality,
                                    uint32_t const* cnt,
                                    uint32_t const* off,
                                    int32_t const* list,
                                    int32_t* seedOf) const {
        auto const tk = tracks.tracks();
        for (uint32_t t : uniform_elements(acc, nT)) {
          if (!legacyPixelTrack(tk, t, minQuality))
            continue;
          const float pt = tk[t].pt();
          const uint32_t b = ptBucketDesc(pt);
          uint32_t rank = off[b];
          for (uint32_t k = off[b]; k < off[b] + cnt[b]; ++k) {
            const uint32_t j = uint32_t(list[k]);
            const float ptj = tk[j].pt();
            rank += ptj > pt || (ptj == pt && j < t);
          }
          seedOf[t] = int32_t(rank);
        }
      }
    };
  }  // namespace

  void launchPixelTrackCount(
      Queue& queue, ::reco::TrackBlocksConstView tracks, uint32_t capacity, int minQuality, uint32_t* counts) {
    constexpr uint32_t kBlock = 256;
    alpaka::exec<Acc1D>(queue,
                        make_workdiv<Acc1D>(divide_up_by(capacity > 0 ? capacity : 1u, kBlock), kBlock),
                        KernelPixelTrackCount{},
                        tracks,
                        capacity,
                        minQuality,
                        counts);
  }

  uint32_t pixelTrackIndexScratchSize(uint32_t nT) { return 3 * kPtBuckets + kPtBucketChunks + 1 + (nT > 0 ? nT : 1u); }

  void launchPixelTrackIndex(Queue& queue,
                             ::reco::TrackBlocksConstView tracks,
                             uint32_t nT,
                             int minQuality,
                             int32_t* seedOf,
                             uint32_t* scratch,
                             uint32_t* nSelected) {
    // scratch: cnt, fill (zeroed here), off [kPtBuckets] each, chunk sums [kPtBucketChunks], the total, the list [nT]
    uint32_t* cnt = scratch;
    uint32_t* fill = cnt + kPtBuckets;
    uint32_t* off = fill + kPtBuckets;
    uint32_t* chunk = off + kPtBuckets;
    int32_t* list = reinterpret_cast<int32_t*>(chunk + kPtBucketChunks + 1);
    auto counters = make_device_view(queue, scratch, 2 * kPtBuckets);
    alpaka::memset(queue, counters, 0x00);
    auto index = make_device_view(queue, seedOf, nT > 0 ? nT : 1u);
    alpaka::memset(queue, index, 0xff);  // -1
    constexpr uint32_t kBlock = 128;
    const uint32_t blocks = divide_up_by(nT > 0 ? nT : 1u, kBlock);
    alpaka::exec<Acc1D>(queue, make_workdiv<Acc1D>(blocks, kBlock), KernelPtBucketCount{}, tracks, nT, minQuality, cnt);
    alpaka::exec<Acc1D>(queue, make_workdiv<Acc1D>(1, kPtBucketChunks), KernelPtBucketChunkSum{}, cnt, chunk);
    alpaka::exec<Acc1D>(queue, make_workdiv<Acc1D>(1, 1), KernelPtBucketChunkScan{}, chunk, nSelected);
    alpaka::exec<Acc1D>(queue, make_workdiv<Acc1D>(1, kPtBucketChunks), KernelPtBucketOffsets{}, cnt, chunk, off);
    alpaka::exec<Acc1D>(
        queue, make_workdiv<Acc1D>(blocks, kBlock), KernelPtBucketFill{}, tracks, nT, minQuality, off, fill, list);
    alpaka::exec<Acc1D>(
        queue, make_workdiv<Acc1D>(blocks, kBlock), KernelPtRank{}, tracks, nT, minQuality, cnt, off, list, seedOf);
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::lstin
