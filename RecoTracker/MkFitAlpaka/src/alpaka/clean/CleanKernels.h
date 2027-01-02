#ifndef RecoTracker_MkFitAlpaka_src_alpaka_clean_CleanKernels_h
#define RecoTracker_MkFitAlpaka_src_alpaka_clean_CleanKernels_h

// Kernels of the device duplicate cleaner (StdSeq::clean_duplicates_sharedhits_*) and of the LST-step quality filter
// (qfilter_n_hits_pixseed + qfilter_nan_n_silly), with deterministic stable compaction.

#include <cstdint>

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/DupCleanParams.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackSoA.h"
#include "RecoTracker/MkFitAlpaka/src/alpaka/clean/CleanFunctions.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::clean {

  using namespace ::mkfitdev::clean;
  using ::mkfitdev::TrackSoAConstView;
  using ::mkfitdev::TrackSoAView;

  // (phi, polar) cells at least as wide as MkFitCore's pre-cuts, so every pair it can flag lies in the same or an
  // adjacent cell (polar clamped into edge cells); a track with non-finite or absurd phi / polar pairs with all tracks.
  constexpr int kNPhiCells = 16;    // width 2 pi / 16 = 0.393
  constexpr int kNPolarCells = 64;  // width 0.375 over [-12, 12)
  constexpr float kPolarCellWidth = 0.375f;
  constexpr float kPolarMin = -0.5f * kNPolarCells * kPolarCellWidth;
  constexpr int kNCells = kNPhiCells * kNPolarCells;
  constexpr float kMaxBinnablePhi = 100.f;
  static_assert(kPolarCellWidth >= kMaxdcth && kMindetaP2 <= kMaxdcth && kTwoPI / kNPhiCells >= kMaxdphi);

  // counters (device int buffer): the length of the wildcard list, filled by KernelPrepare, read by KernelWildcardPairs
  enum Counter : int { kCntWildcard = 0, kNCounters = 1 };

  constexpr int kScanThreads = 256;  // at most this many threads per block of KernelScanOneBlock

  // Exclusive prefix scan of in[0..n) into out[0..n], out[n] = total; one block, deterministic. n is read on device
  // from *nPtr (else nConst) so that no host synchronisation is needed. TSum holds the total, which can exceed an int.
  struct KernelScanOneBlock {
    template <typename TSum>
    ALPAKA_FN_ACC void operator()(Acc1D const& acc, const int* in, TSum* out, const int32_t* nPtr, int nConst) const {
      const int nIn = nPtr ? *nPtr : nConst;
      auto& partial = alpaka::declareSharedVar<TSum[kScanThreads], __COUNTER__>(acc);
      const int nThr = static_cast<int>(alpaka::getWorkDiv<alpaka::Block, alpaka::Threads>(acc)[0u]);
      const int tid = static_cast<int>(alpaka::getIdx<alpaka::Block, alpaka::Threads>(acc)[0u]);
      const int chunk = cms::alpakatools::divide_up_by(nIn, nThr);
      const int begin = tid * chunk;
      const int end = (begin + chunk < nIn) ? begin + chunk : nIn;
      TSum sum = 0;
      for (int k = begin; k < end; ++k)
        sum += in[k];
      partial[tid] = sum;
      alpaka::syncBlockThreads(acc);
      if (tid == 0) {
        TSum run = 0;
        for (int k = 0; k < nThr; ++k) {
          const TSum value = partial[k];
          partial[k] = run;
          run += value;
        }
        out[nIn] = run;
      }
      alpaka::syncBlockThreads(acc);
      TSum run = partial[tid];
      for (int k = begin; k < end; ++k) {
        const int value = in[k];
        out[k] = run;
        run += value;
      }
    }
  };

  // Per track: direction (trackDirection), hasPixel (pixelPriority), cell, clear flags, count cell occupancy.
  struct KernelPrepare {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  TrackSoAConstView trk,
                                  DupCleanParams params,
                                  TrackDirection* dir,
                                  int8_t* hasPix,
                                  int* cell,
                                  int* flags,
                                  int* cellCount,
                                  int* wild,
                                  int* counters) const {
      const int nTracks = trk.nTracks();
      for (int32_t i : cms::alpakatools::uniform_elements(acc, nTracks)) {
        flags[i] = 0;
        dir[i] = trackDirection(trk, i, params);
        const float polar = dir[i].polar;
        hasPix[i] = (params.pixelPriority && hasPixelHits(trk, i, params)) ? 1 : 0;
        const float phi = dir[i].phi;
        if (!isFinite(polar) || !isFinite(phi) || alpaka::math::abs(acc, phi) > kMaxBinnablePhi) {
          cell[i] = -1;
          const int slot = alpaka::atomicAdd(acc, &counters[kCntWildcard], 1, alpaka::hierarchy::Grids{});
          wild[slot] = i;
          continue;
        }
        // full wrap into [-pi, pi) for binning only (the decision uses MkFitCore's squashPhiMinimal)
        float ph = phi - kTwoPI * alpaka::math::floor(acc, (phi + kPI) / kTwoPI);
        int ip = static_cast<int>((ph + kPI) * (kNPhiCells / kTwoPI));
        ip = ip < 0 ? 0 : (ip >= kNPhiCells ? kNPhiCells - 1 : ip);
        const float fc = (polar - kPolarMin) / kPolarCellWidth;
        int ic = fc < 0.f ? 0 : (fc >= float(kNPolarCells) ? kNPolarCells - 1 : static_cast<int>(fc));
        const int cl = ic * kNPhiCells + ip;
        cell[i] = cl;
        alpaka::atomicAdd(acc, &cellCount[cl], 1, alpaka::hierarchy::Grids{});
      }
    }
  };

  // Fill cell contents (order inside a cell is irrelevant for the result).
  struct KernelFill {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  TrackSoAConstView trk,
                                  const int* cell,
                                  const int* cellStart,
                                  int* cellCursor,
                                  int* cellContent) const {
      const int nTracks = trk.nTracks();
      for (int32_t i : cms::alpakatools::uniform_elements(acc, nTracks)) {
        const int cl = cell[i];
        if (cl < 0)
          continue;
        // always inside the cell: cellStart is the scan of cellCount over the same cell[] values
        const int pos = cellStart[cl] + alpaka::atomicAdd(acc, &cellCursor[cl], 1, alpaka::hierarchy::Grids{});
        if (pos < cellStart[cl + 1])
          cellContent[pos] = i;
      }
    }
  };

  // Neighbour cell k (0..8) of cell cl, or -1 if outside the polar range.
  ALPAKA_FN_HOST_ACC inline int neighbourCell(int cl, int k) {
    const int ic = cl / kNPhiCells + (k / 3 - 1);
    if (ic < 0 || ic >= kNPolarCells)
      return -1;
    const int ip = (cl % kNPhiCells + (k % 3 - 1) + kNPhiCells) % kNPhiCells;
    return ic * kNPhiCells + ip;
  }

  // Number of partner slots of each track: total occupancy of its 3x3 neighbourhood.
  struct KernelCountPairs {
    ALPAKA_FN_ACC void operator()(
        Acc1D const& acc, TrackSoAConstView trk, const int* cell, const int* cellStart, int* pairCount) const {
      const int nTracks = trk.nTracks();
      for (int32_t i : cms::alpakatools::uniform_elements(acc, nTracks)) {
        const int cl = cell[i];
        int nSlots = 0;
        if (cl >= 0) {
          for (int k = 0; k < 9; ++k) {
            const int nc = neighbourCell(cl, k);
            if (nc >= 0)
              nSlots += cellStart[nc + 1] - cellStart[nc];
          }
        }
        pairCount[i] = nSlots;
      }
    }
  };

  ALPAKA_FN_ACC inline void applyPair(Acc1D const& acc,
                                      TrackSoAConstView trk,
                                      const TrackDirection* dir,
                                      const int8_t* hasPix,
                                      int i,
                                      int j,
                                      DupCleanParams const& params,
                                      int* flags) {
    const int loser = dupPairDecision(trk, dir, hasPix, i, j, params);
    if (loser >= 0)
      alpaka::atomicOr(acc, &flags[loser], 1, alpaka::hierarchy::Grids{});
  }

  // Calls body(g) for every g of [0, n) once, the grid sharing them as uniform_elements does. A pair list can be longer
  // than the 32-bit range of uniform_elements, so it runs in tiles of at most tileSize elements.
  constexpr uint32_t kPairTileSize = 1u << 30;
  template <typename TBody>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void forEachOfLongRange(Acc1D const& acc,
                                                         uint64_t n,
                                                         TBody const& body,
                                                         uint32_t tileSize = kPairTileSize) {
    for (uint64_t begin = 0; begin < n; begin += tileSize) {
      const uint32_t nTile = n - begin < tileSize ? static_cast<uint32_t>(n - begin) : tileSize;
      for (uint32_t element : cms::alpakatools::uniform_elements(acc, nTile))
        body(begin + element);
    }
  }

  // One thread per candidate pair: global pair index -> (track i, neighbour slot) -> partner j; pairs with j <= i
  // are skipped so each unordered pair is decided once, oriented as MkFitCore (itrack < jtrack).
  struct KernelPairs {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  TrackSoAConstView trk,
                                  const TrackDirection* dir,
                                  const int8_t* hasPix,
                                  const int* cell,
                                  const int* cellStart,
                                  const int* cellContent,
                                  const uint64_t* pairOffset,
                                  DupCleanParams params,
                                  int* flags) const {
      const int nTracks = trk.nTracks();
      const uint64_t nPairs = pairOffset[nTracks];
      // Per-thread walk state: consecutive pair indices of a thread advance incrementally, otherwise (GPU grid stride)
      // the track is found by binary search; both give the same (i, j) for a pair index.
      int i = -1, k = 0, slot = 0;
      uint64_t gNext = 0;
      forEachOfLongRange(acc, nPairs, [&](uint64_t g) {
        if (g == gNext && i >= 0) {
          if (g < pairOffset[i + 1]) {
            ++slot;  // next slot of the same track
          } else {
            while (pairOffset[i + 1] <= g)  // next track with slots
              ++i;
            k = 0;
            slot = g - pairOffset[i];
          }
        } else {
          // last i with pairOffset[i] <= g (binary search; pairOffset is non-decreasing)
          int lo = 0, hi = nTracks - 1;
          while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (pairOffset[mid] <= g)
              lo = mid;
            else
              hi = mid - 1;
          }
          i = lo;
          k = 0;
          slot = g - pairOffset[i];
        }
        gNext = g + 1;
        const int cl = cell[i];
        // walk the neighbour cells from k: find the cell holding the slot
        int nc = neighbourCell(cl, k);
        int sz = nc >= 0 ? cellStart[nc + 1] - cellStart[nc] : 0;
        while (slot >= sz) {
          slot -= sz;
          ++k;
          nc = neighbourCell(cl, k);
          sz = nc >= 0 ? cellStart[nc + 1] - cellStart[nc] : 0;
        }
        const int j = cellContent[cellStart[nc] + slot];
        if (j > i)
          applyPair(acc, trk, dir, hasPix, i, j, params, flags);
      });
    }
  };

  // Wildcard tracks against every other track (none expected on real events).
  struct KernelWildcardPairs {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                  TrackSoAConstView trk,
                                  const TrackDirection* dir,
                                  const int8_t* hasPix,
                                  const int* wild,
                                  DupCleanParams params,
                                  int* flags,
                                  const int* counters) const {
      const int nTracks = trk.nTracks();
      const uint64_t nw = counters[kCntWildcard];
      forEachOfLongRange(acc, nw * nTracks, [&](uint64_t g) {
        const int wildTrk = wild[g / nTracks];
        const int other = g % nTracks;
        if (other != wildTrk)
          applyPair(acc,
                    trk,
                    dir,
                    hasPix,
                    wildTrk < other ? wildTrk : other,
                    wildTrk < other ? other : wildTrk,
                    params,
                    flags);
      });
    }
  };

  // duplicate column from the flags; keep = !duplicate
  struct KernelWriteDupFlags {
    ALPAKA_FN_ACC void operator()(Acc1D const& acc, TrackSoAView trk, const int* flags, int* keep) const {
      const int nTracks = trk.nTracks();
      for (int32_t i : cms::alpakatools::uniform_elements(acc, nTracks)) {
        trk[i].duplicate() = flags[i] ? 1 : 0;
        keep[i] = flags[i] ? 0 : 1;
      }
    }
  };

  // Stable compaction of rows with keep != 0 (std::remove_if / filter_comb_cands order); dest from the exclusive scan.
  // For rows before the final fit: `outer`, which only the fit writes, is marked empty.
  struct KernelCompact {
    ALPAKA_FN_ACC void operator()(
        Acc1D const& acc, TrackSoAConstView in, TrackSoAView out, const int* keep, const int* dest) const {
      const int nIn = in.nTracks();
      if (cms::alpakatools::once_per_grid(acc)) {
        out.nTracks() = dest[nIn];
        out.nOverflowTracks() = in.nOverflowTracks();
        out.nOverflowHits() = in.nOverflowHits();
      }
      for (int32_t i : cms::alpakatools::uniform_elements(acc, nIn)) {
        if (!keep[i])
          continue;
        const int row = dest[i];
        out[row].params() = in[i].params();
        out[row].errors() = in[i].errors();
        out[row].charge() = in[i].charge();
        out[row].chi2() = in[i].chi2();
        out[row].score() = in[i].score();
        out[row].label() = in[i].label();
        out[row].nTotalHits() = in[i].nTotalHits();
        out[row].nFoundHits() = in[i].nFoundHits();
        out[row].nSeedHits() = in[i].nSeedHits();
        out[row].etaRegion() = in[i].etaRegion();
        out[row].algorithm() = in[i].algorithm();
        out[row].nOverlaps() = in[i].nOverlaps();
        out[row].duplicate() = in[i].duplicate();
        out[row].outer().hot = -1;
        out[row].outer().valid = 0;
        const int nh = in[i].nTotalHits() > ::mkfitdev::kMaxTrkHits ? ::mkfitdev::kMaxTrkHits : in[i].nTotalHits();
        for (int ih = 0; ih < nh; ++ih)
          out[row].hits().hot[ih] = in[i].hits().hot[ih];
      }
    }
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::clean

#endif
