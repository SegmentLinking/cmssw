#ifndef RecoTracker_MkFitAlpaka_src_alpaka_hits_EventOfHitsKernels_h
#define RecoTracker_MkFitAlpaka_src_alpaka_hits_EventOfHitsKernels_h

// Device EventOfHits: per-layer phi/q binning reproducing mkfit::LayerOfHits; hits ordered by (key, original index) as
// MkFitCore's stable radix sort, by a rank that does not depend on atomics (its small-layer std::sort is not stable).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "HeterogeneousCore/AlpakaInterface/interface/prefixScan.h"
#include "HeterogeneousCore/AlpakaInterface/interface/warpsize.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/alpaka/EventOfHitsDeviceCollections.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/EventOfHitsSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/HitsMath.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/HitSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/LayerOfHitsAccess.h"
#include "RecoTracker/MkFitAlpaka/interface/math/vdtMath.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::hits {

  using ::mkfitdev::BinnedHitSoA;
  using ::mkfitdev::BinSoA;
  using ::mkfitdev::DeadRegionDev;
  using ::mkfitdev::HitSoA;
  using ::mkfitdev::LayerSoA;
  using ::mkfitdev::hitsmath::toBin;
  using ::mkfitdev::vdt::fast_atan2f;

  constexpr uint32_t kInvalid = 0xffffffffu;
  // fine phi bits (below the phi N-bin; q has as many), the q N-bin position in the masked key, and the position of the
  // fine phi bits on top of the per-hit (fine phi, bin) and (fine phi, row) words
  constexpr uint32_t kFineBits = ::mkfitdev::kPhiBitsM - ::mkfitdev::kPhiBitsN;
  static_assert(kFineBits == ::mkfitdev::kQBitsM - ::mkfitdev::kQBitsN);
  constexpr uint32_t kFineMask = (1u << kFineBits) - 1;
  constexpr uint32_t kKeyQNShift = ::mkfitdev::kPhiBitsM + kFineBits;
  constexpr uint32_t kFineShift = 32 - kFineBits;
  constexpr uint32_t kGBinMask = (1u << kFineShift) - 1;   // global bin index bits of the per-hit (fine phi, bin) word
  constexpr uint32_t kStRowMask = (1u << kFineShift) - 1;  // hit row bits of the staged (fine phi, row) word
  constexpr uint32_t kBlock = 256;                         // threads per block on GPU backends (= phi bins per q row)

  // LayerOfHits::HitInfo
  struct HitInfoDev {
    float phi, q, q_half_length, qbar;
  };

  // Phi half-extent of a hit from its covariance (HitStructures.cc), sigma_phi^2 = (y^2 exx - 2xy exy + x^2 eyy) / r^4;
  // MkFitCore returns early for r2 <= 0, the select gives the same value without a branch.
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE float hit_phi_half_extent_of(
      float x, float y, float exx, float exy, float eyy, float hl_fac) {
    const float r2 = x * x + y * y;
    const float var_phi = (y * y * exx - 2.0f * x * y * exy + x * x * eyy) / (r2 * r2);
    return r2 <= 0.0f ? 0.0f : hl_fac * sqrtf(var_phi > 0.0f ? var_phi : 0.0f);
  }

  // hl_fac * sigma_r, the hit's radial half-extent; barrel only (HitStructures.cc).
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE float hit_r_half_extent_of(
      float x, float y, float exx, float exy, float eyy, float hl_fac) {
    const float r2 = x * x + y * y;
    const float var_r = (x * x * exx + 2.0f * x * y * exy + y * y * eyy) / r2;
    return r2 <= 0.0f ? 0.0f : hl_fac * sqrtf(var_r > 0.0f ? var_r : 0.0f);
  }

  // registerHit's hl_fac = is_pixel() ? 3 : sqrt(3)
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE float hitHalfLengthFactor(bool pixel) { return pixel ? 3.0f : sqrtf(3.0f); }

  // LayerOfHits::HitInfo phi_half_extent and qbar_half_extent of a hit (registerHit), computed apart from binHit:
  // shared subexpressions would change the fused multiply-adds the compiler forms there
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void hitExtents(
      float x, float y, float exx, float exy, float eyy, bool barrel, bool pixel, float& phiHalf, float& qbarHalf) {
    const float hl_fac = hitHalfLengthFactor(pixel);
    phiHalf = hit_phi_half_extent_of(x, y, exx, exy, eyy, hl_fac);
    qbarHalf = barrel ? hit_r_half_extent_of(x, y, exx, exy, eyy, hl_fac) : 0.0f;
  }

  // Per hit (LayerOfHits::registerHit): the hit info and the masked binnor key (B_pair(phiM, qM).mask_A2_M_bins()),
  // branch-free, so that the CPU loop vectorizes.
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE uint32_t binHit(float x,
                                                      float y,
                                                      float z,
                                                      float hlArg,  // barrel ? e22 : e00 + e11 (loaded by the caller)
                                                      bool barrel,
                                                      bool pixel,
                                                      float qmin,
                                                      float qMLbhp,
                                                      float qMFac,
                                                      uint32_t qLastM,
                                                      float phiRMin,
                                                      float phiMFac,
                                                      HitInfoDev& info) {
    const float phi = fast_atan2f(y, x);   // Hit::phi()
    const float r = sqrtf(x * x + y * y);  // Hit::r()
    const float q = barrel ? z : r;        // Hit::z() / Hit::r()
    // hl_fac = is_pixel() ? 3 : sqrt(3); half_length, qbar as registerHit
    // (one sqrt of the selected argument: the same operations as MkFitCore on either branch)
    const float hlFac = hitHalfLengthFactor(pixel);
    info = HitInfoDev{phi, q, hlFac * sqrtf(hlArg), barrel ? r : z};
    // register_entry_safe: axis_pow2_u1::from_R_to_M_bin_safe, axis::from_R_to_M_bin_safe
    const uint32_t phiM = toBin((phi - phiRMin) * phiMFac) & ::mkfitdev::kPhiMaskM;
    const uint32_t qMIn = uint32_t(toBin((q - qmin) * qMFac));
    const uint32_t qM = q <= qmin ? 0u : (q >= qMLbhp ? qLastM : qMIn);
    // B_pair(phiM, qM).mask_A2_M_bins(): drop the 8 fine bits of q
    return ((qM << ::mkfitdev::kPhiBitsM) | phiM) & ~(kFineMask << ::mkfitdev::kPhiBitsM);
  }

  // 1. Per hit (LayerOfHits::registerHit): phi, q, masked binnor key, global N-bin, hit info; histogram per bin.
  struct KernelBinHits {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  HitSoA::ConstView hits,
                                  LayerSoA::ConstView layers,
                                  uint32_t nHits,
                                  uint32_t* __restrict__ gbinKey,
                                  HitInfoDev* __restrict__ info,
                                  uint32_t* __restrict__ binCnt) const {
      // raw column pointers in the per-hit loop (the SoA element accessors range-check every access)
      const auto hm = hits.metadata();
      const float* __restrict__ hx = hm.addressOf_x();
      const float* __restrict__ hy = hm.addressOf_y();
      const float* __restrict__ hz = hm.addressOf_z();
      const float* __restrict__ he00 = hm.addressOf_e00();
      const float* __restrict__ he11 = hm.addressOf_e11();
      const float* __restrict__ he22 = hm.addressOf_e22();
      const int8_t* __restrict__ hlay = hm.addressOf_layer();
      const auto lm = layers.metadata();
      const uint8_t* __restrict__ lBarrel = lm.addressOf_isBarrel();
      const uint8_t* __restrict__ lPixel = lm.addressOf_isPixel();
      const float* __restrict__ lQMin = lm.addressOf_qRMin();
      const float* __restrict__ lQMLbhp = lm.addressOf_qMLbhp();
      const float* __restrict__ lQMFac = lm.addressOf_qMFac();
      const uint16_t* __restrict__ lQLastM = lm.addressOf_qLastMBin();
      const uint32_t* __restrict__ lBinBegin = lm.addressOf_binBegin();
      const float phiRMin = layers.phiRMin(), phiMFac = layers.phiMFac();
      // one element per thread on GPU backends; the CPU backends vectorize the first loop of a block
      const uint32_t elems = alpaka::getWorkDiv<alpaka::Thread, alpaka::Elems>(acc)[0u];
      const uint32_t thread = alpaka::getIdx<alpaka::Grid, alpaka::Threads>(acc)[0u];
      const uint32_t threads = alpaka::getWorkDiv<alpaka::Grid, alpaka::Threads>(acc)[0u];
      for (uint32_t first = thread * elems; first < nHits; first += threads * elems) {
        const uint32_t last = first + elems < nHits ? first + elems : nHits;
        for (uint32_t i = first; i < last; ++i) {
          const int32_t lraw = hlay[i];
          const int32_t l = lraw < 0 ? 0 : lraw;  // unregistered hits: computed on layer 0, marked invalid below
          const uint32_t masked = binHit(hx[i],
                                         hy[i],
                                         hz[i],
                                         lBarrel[l] ? he22[i] : he00[i] + he11[i],
                                         lBarrel[l],
                                         lPixel[l],
                                         lQMin[l],
                                         lQMLbhp[l],
                                         lQMFac[l],
                                         lQLastM[l],
                                         phiRMin,
                                         phiMFac,
                                         info[i]);
          const uint32_t qN = masked >> kKeyQNShift;
          const uint32_t phiN = (masked >> kFineBits) & ::mkfitdev::kPhiMaskN;
          // global N-bin with the key's fine phi bits on top: all that the later steps need of the key (inside one
          // bin the masked key differs only in those bits)
          gbinKey[i] =
              lraw < 0 ? kInvalid
                       : (((masked & kFineMask) << kFineShift) | (lBinBegin[l] + qN * ::mkfitdev::kNPhiBins + phiN));
        }
        for (uint32_t i = first; i < last; ++i) {
          const uint32_t g = gbinKey[i];
          if (g != kInvalid)
            alpaka::atomicAdd(acc, &binCnt[g & kGBinMask], 1u, alpaka::hierarchy::Blocks{});
        }
      }
    }
  };

  // 2. Per q row (256 phi bins): inclusive scan of the bin counts, row total.
  struct KernelScanRows {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  uint32_t nRows,
                                  uint32_t const* __restrict__ binCnt,
                                  uint32_t* __restrict__ binIncl,
                                  uint32_t* __restrict__ rowTot) const {
      auto& ws = alpaka::declareSharedVar<uint32_t[cms::alpakatools::warpSize], __COUNTER__>(acc);
      for (uint32_t r : cms::alpakatools::independent_groups(acc, nRows)) {
        cms::alpakatools::blockPrefixScan(acc,
                                          binCnt + r * ::mkfitdev::kNPhiBins,
                                          binIncl + r * ::mkfitdev::kNPhiBins,
                                          int32_t(::mkfitdev::kNPhiBins),
                                          ws);
        alpaka::syncBlockThreads(acc);
        if (cms::alpakatools::once_per_block(acc))
          rowTot[r] = binIncl[r * ::mkfitdev::kNPhiBins + ::mkfitdev::kNPhiBins - 1];
        alpaka::syncBlockThreads(acc);
      }
    }
  };

  // 3. Per layer: inclusive scan of its row totals (<= 256 rows), layer total, row -> layer map.
  struct KernelScanLayerRows {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  LayerSoA::ConstView layers,
                                  uint32_t nLayers,
                                  uint32_t const* __restrict__ rowTot,
                                  uint32_t* __restrict__ rowIncl,
                                  uint32_t* __restrict__ rowLayer,
                                  uint32_t* __restrict__ layerTot) const {
      auto& ws = alpaka::declareSharedVar<uint32_t[cms::alpakatools::warpSize], __COUNTER__>(acc);
      for (uint32_t l : cms::alpakatools::independent_groups(acc, nLayers)) {
        const uint32_t r0 = layers[l].binBegin() / ::mkfitdev::kNPhiBins;
        const uint32_t nr = layers[l].nQBins();
        cms::alpakatools::blockPrefixScan(acc, rowTot + r0, rowIncl + r0, int32_t(nr), ws);
        alpaka::syncBlockThreads(acc);
        for (uint32_t k : cms::alpakatools::independent_group_elements(acc, nr)) {
          rowLayer[r0 + k] = l;
          if (k == nr - 1)
            layerTot[l] = rowIncl[r0 + k];
        }
        alpaka::syncBlockThreads(acc);
      }
    }
  };

  // 4. One block: scan of layer totals -> hitBegin, nHits.
  struct KernelScanLayers {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  LayerSoA::View layers,
                                  uint32_t nLayers,
                                  uint32_t const* __restrict__ layerTot,
                                  uint32_t* __restrict__ layerIncl) const {
      auto& ws = alpaka::declareSharedVar<uint32_t[cms::alpakatools::warpSize], __COUNTER__>(acc);
      for ([[maybe_unused]] uint32_t g : cms::alpakatools::independent_groups(acc, 1u)) {
        cms::alpakatools::blockPrefixScan(acc, layerTot, layerIncl, int32_t(nLayers), ws);
        alpaka::syncBlockThreads(acc);
        for (uint32_t l : cms::alpakatools::independent_group_elements(acc, nLayers)) {
          layers[l].nHits() = layerTot[l];
          layers[l].hitBegin() = layerIncl[l] - layerTot[l];
        }
      }
    }
  };

  // 5. Per bin: C_pair (first = internal index in layer, 0 when empty), global start of the bin's hits, dead flag
  //    cleared (step 9 sets it).
  struct KernelFinalizeBins {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  LayerSoA::View layers,
                                  BinSoA::View bins,
                                  uint32_t nBins,
                                  uint32_t const* __restrict__ binCnt,
                                  uint32_t const* __restrict__ binIncl,
                                  uint32_t const* __restrict__ rowTot,
                                  uint32_t const* __restrict__ rowIncl,
                                  uint32_t const* __restrict__ rowLayer,
                                  uint32_t* __restrict__ binStart) const {
      const uint32_t* __restrict__ lHitBegin = layers.metadata().addressOf_hitBegin();
      uint32_t* __restrict__ bContent = bins.metadata().addressOf_content();
      uint32_t* __restrict__ bDead = bins.metadata().addressOf_dead();
      for (uint32_t b : cms::alpakatools::uniform_elements(acc, nBins)) {
        const uint32_t r = b / ::mkfitdev::kNPhiBins;
        const uint32_t l = rowLayer[r];
        const uint32_t c = binCnt[b];
        const uint32_t first = (rowIncl[r] - rowTot[r]) + (binIncl[b] - c);  // internal index in the layer
        binStart[b] = lHitBegin[l] + first;
        bDead[b] = 0;
        if (c == 0) {
          bContent[b] = 0;
          continue;
        }
        if (first > ::mkfitdev::kBinFirstMask)
          alpaka::atomicAdd(acc, &layers.nOverflowFirst(), 1u, alpaka::hierarchy::Blocks{});
        if (c > ::mkfitdev::kBinCountMask)
          alpaka::atomicAdd(acc, &layers.nOverflowCount(), 1u, alpaka::hierarchy::Blocks{});
        bContent[b] =
            (first & ::mkfitdev::kBinFirstMask) | ((c & ::mkfitdev::kBinCountMask) << ::mkfitdev::kBinFirstBits);
      }
    }
  };

  // 6. Per hit: unordered bin membership; only the (fine phi, row) word is staged at the hit's slot (one 32-bit
  //    scattered store per hit); the ranking reads the hit's original index and info by row (order fixed in step 7).
  struct KernelFillMembers {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  uint32_t nHits,
                                  uint32_t const* __restrict__ gbinKey,
                                  uint32_t const* __restrict__ binStart,
                                  uint32_t* __restrict__ binFill,
                                  uint32_t* __restrict__ stKeyRow) const {
      for (uint32_t i : cms::alpakatools::uniform_elements(acc, nHits)) {
        const uint32_t g = gbinKey[i];
        if (g == kInvalid)
          continue;
        const uint32_t b = g & kGBinMask;
        const uint32_t p = binStart[b] + alpaka::atomicAdd(acc, &binFill[b], 1u, alpaka::hierarchy::Blocks{});
        // inside one bin the key differs only in its 8 lowest bits (fine phi): (fine phi, row) is unique and its
        // order is the MkFitCore order
        stKeyRow[p] = (g & ~kGBinMask) | i;
      }
    }
  };

  // 7. Per bin: deterministic in-bin rank of each member by (key, row) = MkFitCore's stable LSD radix order; writes the
  //    MkFitCore-ordered rows (LayerOfHits::endRegistrationOfHits) with the hit extents.
  struct KernelRankAndStore {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  BinnedHitSoA::View out,
                                  uint32_t nBins,
                                  uint32_t const* __restrict__ binCnt,
                                  uint32_t const* __restrict__ binStart,
                                  uint32_t const* __restrict__ stKeyRow,
                                  HitSoA::ConstView hits,
                                  LayerSoA::ConstView layers,
                                  HitInfoDev const* __restrict__ info) const {
      const uint32_t nPixel = hits.nPixel();
      const auto hm = hits.metadata();
      const float* __restrict__ hx = hm.addressOf_x();
      const float* __restrict__ hy = hm.addressOf_y();
      const float* __restrict__ he00 = hm.addressOf_e00();
      const float* __restrict__ he10 = hm.addressOf_e10();
      const float* __restrict__ he11 = hm.addressOf_e11();
      const int8_t* __restrict__ hlay = hm.addressOf_layer();
      const uint8_t* __restrict__ lBarrel = layers.metadata().addressOf_isBarrel();
      const uint8_t* __restrict__ lPixel = layers.metadata().addressOf_isPixel();
      auto om = out.metadata();
      uint32_t* __restrict__ oRank = om.addressOf_rank();
      float* __restrict__ oPhi = om.addressOf_phi();
      float* __restrict__ oQ = om.addressOf_q();
      float* __restrict__ oHL = om.addressOf_qHalfLength();
      float* __restrict__ oQbar = om.addressOf_qbar();
      float* __restrict__ oPhiHalf = om.addressOf_phiHalfExtent();
      float* __restrict__ oQbarHalf = om.addressOf_qbarHalfExtent();
      for (uint32_t b : cms::alpakatools::uniform_elements(acc, nBins)) {
        const uint32_t c = binCnt[b];
        if (c == 0)
          continue;
        const uint32_t s = binStart[b];
        if (c == 1) {  // most bins: rank 0
          const uint32_t row = stKeyRow[s] & kStRowMask;
          const HitInfoDev hi = info[row];
          oRank[s] = ::mkfitdev::originalIndex(row, nPixel);
          oPhi[s] = hi.phi;
          oQ[s] = hi.q;
          oHL[s] = hi.q_half_length;
          oQbar[s] = hi.qbar;
          const int32_t l = hlay[row];
          hitExtents(
              hx[row], hy[row], he00[row], he10[row], he11[row], lBarrel[l], lPixel[l], oPhiHalf[s], oQbarHalf[s]);
          continue;
        }
        for (uint32_t m = s; m < s + c; ++m) {
          const uint32_t km = stKeyRow[m];
          uint32_t rank = 0;
          for (uint32_t n = s; n < s + c; ++n)
            rank += stKeyRow[n] < km ? 1u : 0u;
          const uint32_t pos = s + rank;
          const uint32_t row = km & kStRowMask;
          const HitInfoDev hi = info[row];
          oRank[pos] = ::mkfitdev::originalIndex(row, nPixel);
          oPhi[pos] = hi.phi;
          oQ[pos] = hi.q;
          oHL[pos] = hi.q_half_length;
          oQbar[pos] = hi.qbar;
          const int32_t l = hlay[row];
          hitExtents(
              hx[row], hy[row], he00[row], he10[row], he11[row], lBarrel[l], lPixel[l], oPhiHalf[pos], oQbarHalf[pos]);
        }
      }
    }
  };

  // 8. Per layer: LayerOfHits::max_hit_q_half_length / max_hit_phi_half_extent of the registered hits,
  //    folded per thread as std::max (NaN skipped as in registerHit) and combined by a tree: no float atomics.
  struct KernelLayerMaxima {
    static_assert((kBlock & (kBlock - 1)) == 0, "the tree halves the block");
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  LayerSoA::View layers,
                                  BinnedHitSoA::ConstView binned,
                                  uint32_t nLayers) const {
      auto& sQ = alpaka::declareSharedVar<float[kBlock], __COUNTER__>(acc);
      auto& sPhi = alpaka::declareSharedVar<float[kBlock], __COUNTER__>(acc);
      const uint32_t nThreads = alpaka::getWorkDiv<alpaka::Block, alpaka::Threads>(acc)[0u];
      const uint32_t t = alpaka::getIdx<alpaka::Block, alpaka::Threads>(acc)[0u];
      const float* __restrict__ hl = binned.metadata().addressOf_qHalfLength();
      const float* __restrict__ phiHalf = binned.metadata().addressOf_phiHalfExtent();
      for (uint32_t l : cms::alpakatools::independent_groups(acc, nLayers)) {
        const uint32_t begin = layers[l].hitBegin();
        float maxQ = 0.0f, maxPhi = 0.0f;
        for (uint32_t i : cms::alpakatools::independent_group_elements(acc, layers[l].nHits())) {
          maxQ = maxQ < hl[begin + i] ? hl[begin + i] : maxQ;
          maxPhi = maxPhi < phiHalf[begin + i] ? phiHalf[begin + i] : maxPhi;
        }
        sQ[t] = maxQ;
        sPhi[t] = maxPhi;
        alpaka::syncBlockThreads(acc);
        // block sizes are powers of two (kBlock on GPU backends, one thread on CPU backends)
        for (uint32_t half = nThreads / 2; half > 0; half /= 2) {
          if (t < half) {
            sQ[t] = sQ[t] < sQ[t + half] ? sQ[t + half] : sQ[t];
            sPhi[t] = sPhi[t] < sPhi[t + half] ? sPhi[t + half] : sPhi[t];
          }
          alpaka::syncBlockThreads(acc);
        }
        if (t == 0) {
          layers[l].maxQHalfLength() = sQ[0];
          layers[l].maxPhiHalfExtent() = sPhi[0];
        }
        alpaka::syncBlockThreads(acc);
      }
    }
  };

  // 9. Per dead region: LayerOfHits::suckInDeads. Regions of neighbouring modules share bins, so the write is atomic.
  struct KernelDeadBins {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  LayerSoA::ConstView layers,
                                  BinnedHitSoA::ConstView binned,
                                  BinSoA::View bins,
                                  uint32_t nDeads,
                                  DeadRegionDev const* __restrict__ deads) const {
      for (uint32_t i : cms::alpakatools::uniform_elements(acc, nDeads)) {
        const DeadRegionDev d = deads[i];
        if (d.layer < 0)  // a module outside the mkFit layers
          continue;
        const ::mkfitdev::LayerOfHitsAccess loh{layers, binned, bins, d.layer};
        const uint32_t qBegin = loh.qBinChecked(d.q1);
        const uint32_t qEnd = alpaka::math::min(acc, loh.qBinChecked(d.q2) + 1u, loh.nQBins());
        const uint32_t phiBegin = loh.phiBinChecked(d.phi1), phiEnd = loh.phiMaskApply(loh.phiBin(d.phi2) + 1);
        for (uint32_t qi = qBegin; qi < qEnd; ++qi) {
          const uint32_t row = layers[d.layer].binBegin() + qi * ::mkfitdev::kNPhiBins;
          for (uint32_t pi = phiBegin; pi != phiEnd; pi = loh.phiMaskApply(pi + 1))
            alpaka::atomicOr(acc, &bins[row + pi].dead(), 1u, alpaka::hierarchy::Blocks{});
        }
      }
    }
  };

  inline uint32_t blocksFor(uint32_t n) { return n == 0 ? 1u : cms::alpakatools::divide_up_by(n, kBlock); }

  // hits that the signed 24-bit index of HitOnTrack can hold, an event with more is not built
  constexpr uint32_t kMaxHits = (1u << 23) - 1;
  static_assert(kMaxHits <= kStRowMask);
  // the layer table (checked where the event setup product is filled) fits the bin bits of the per-hit word
  static_assert(::mkfitdev::kMaxLayers * (1u << ::mkfitdev::kQBitsN) * ::mkfitdev::kNPhiBins < kGBinMask);

  // 8. per-layer maxima of the hit extents
  inline void enqueueLayerMaxima(Queue& queue, EventOfHitsViews const& d) {
    const uint32_t nLayers = d.layers.metadata().size();
    alpaka::exec<Acc1D>(queue,
                        cms::alpakatools::make_workdiv<Acc1D>(nLayers == 0 ? 1u : nLayers, kBlock),
                        KernelLayerMaxima{},
                        d.layers,
                        d.binnedHits,
                        nLayers);
  }

  // 9. dead regions (copied per event; empty = nothing enqueued)
  inline void enqueueDeadBins(Queue& queue, EventOfHitsViews const& d, std::vector<DeadRegionDev> const& deads) {
    if (deads.empty())
      return;
    const uint32_t nDeads = deads.size();
    auto deadsHost = cms::alpakatools::make_host_buffer<DeadRegionDev[]>(queue, nDeads);
    std::copy(deads.begin(), deads.end(), deadsHost.data());
    auto deadsDevice = cms::alpakatools::make_device_buffer<DeadRegionDev[]>(queue, nDeads);
    alpaka::memcpy(queue, deadsDevice, deadsHost);
    alpaka::exec<Acc1D>(queue,
                        cms::alpakatools::make_workdiv<Acc1D>(blocksFor(nDeads), kBlock),
                        KernelDeadBins{},
                        d.layers,
                        d.binnedHits,
                        d.bins,
                        nDeads,
                        deadsDevice.data());
  }

  // Builds the binning of the first nHits rows of d.hits into d.layers, d.binnedHits and d.bins (inputs: d.hits with
  // layer = -1 unregistered, the static part of d.layers); deads may be empty. Returns false (nothing enqueued) with more
  // than kMaxHits hits.
  inline bool buildEventOfHits(Queue& queue,
                               uint32_t nHits,
                               EventOfHitsViews d,
                               std::vector<DeadRegionDev> const& deads) {
    const uint32_t nLayers = d.layers.metadata().size();
    const uint32_t nBins = d.bins.metadata().size();
    const uint32_t nRows = nBins / ::mkfitdev::kNPhiBins;
    if (nHits > kMaxHits)
      return false;

    using cms::alpakatools::make_device_buffer;
    auto makeBuffer = [&queue](uint32_t n) { return make_device_buffer<uint32_t[]>(queue, n == 0 ? 1u : n); };
    using cms::alpakatools::make_workdiv;
    auto gbinKey = makeBuffer(nHits), stKeyRow = makeBuffer(nHits);
    auto info = make_device_buffer<HitInfoDev[]>(queue, nHits == 0 ? 1u : nHits);
    auto binCnt = makeBuffer(nBins), binIncl = makeBuffer(nBins), binStart = makeBuffer(nBins),
         binFill = makeBuffer(nBins);
    auto rowTot = makeBuffer(nRows), rowIncl = makeBuffer(nRows), rowLayer = makeBuffer(nRows);
    auto layerTot = makeBuffer(nLayers), layerIncl = makeBuffer(nLayers);
    alpaka::memset(queue, binCnt, 0);
    alpaka::memset(queue, binFill, 0);

    alpaka::exec<Acc1D>(queue,
                        make_workdiv<Acc1D>(blocksFor(nHits), kBlock),
                        KernelBinHits{},
                        d.hits,
                        d.layers,
                        nHits,
                        gbinKey.data(),
                        info.data(),
                        binCnt.data());
    alpaka::exec<Acc1D>(queue,
                        make_workdiv<Acc1D>(nRows, kBlock),
                        KernelScanRows{},
                        nRows,
                        binCnt.data(),
                        binIncl.data(),
                        rowTot.data());
    alpaka::exec<Acc1D>(queue,
                        make_workdiv<Acc1D>(nLayers, kBlock),
                        KernelScanLayerRows{},
                        d.layers,
                        nLayers,
                        rowTot.data(),
                        rowIncl.data(),
                        rowLayer.data(),
                        layerTot.data());
    alpaka::exec<Acc1D>(queue,
                        make_workdiv<Acc1D>(1u, kBlock),
                        KernelScanLayers{},
                        d.layers,
                        nLayers,
                        layerTot.data(),
                        layerIncl.data());
    alpaka::exec<Acc1D>(queue,
                        make_workdiv<Acc1D>(blocksFor(nBins), kBlock),
                        KernelFinalizeBins{},
                        d.layers,
                        d.bins,
                        nBins,
                        binCnt.data(),
                        binIncl.data(),
                        rowTot.data(),
                        rowIncl.data(),
                        rowLayer.data(),
                        binStart.data());
    alpaka::exec<Acc1D>(queue,
                        make_workdiv<Acc1D>(blocksFor(nHits), kBlock),
                        KernelFillMembers{},
                        nHits,
                        gbinKey.data(),
                        binStart.data(),
                        binFill.data(),
                        stKeyRow.data());
    alpaka::exec<Acc1D>(queue,
                        make_workdiv<Acc1D>(blocksFor(nBins), kBlock),
                        KernelRankAndStore{},
                        d.binnedHits,
                        nBins,
                        binCnt.data(),
                        binStart.data(),
                        stKeyRow.data(),
                        d.hits,
                        d.layers,
                        info.data());
    enqueueLayerMaxima(queue, d);
    enqueueDeadBins(queue, d, deads);
    // scratch buffers are released at scope exit; the caching allocator keeps them stream-ordered
    return true;
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::hits

#endif
