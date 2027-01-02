#ifndef RecoTracker_MkFitAlpaka_src_alpaka_RowBatches_h
#define RecoTracker_MkFitAlpaka_src_alpaka_RowBatches_h

// The Matriplex batches of the fits: rows with the same key (hit count) share a batch, as in MkFitCore.

#include <cstdint>

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev {

  // One row per thread in blocks of `threads` on GPU backends; all rows on one thread on CPU backends, to fill batches.
  inline WorkDiv<Dim1D> rowBatchWorkDiv(uint32_t nRows, uint32_t threads) {
    const uint32_t rowsPerBlock = cms::alpakatools::requires_single_thread_per_block_v<Acc1D> ? nRows : threads;
    return cms::alpakatools::make_workdiv<Acc1D>(cms::alpakatools::divide_up_by(nRows, rowsPerBlock), rowsPerBlock);
  }

  // Calls fit(batch, nBatch, key) for batches of up to N of the thread's rows, in row order, with the same key in
  // [0, kKeys); a row with a negative key is left out. At N = 1 every row is a batch.
  template <int N, int kKeys, typename TRows, typename TKey, typename TFit>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void forRowBatches(TRows const& rows, TKey const& rowKey, TFit const& fit) {
    constexpr int kLists = N == 1 ? 1 : kKeys;
    int batches[kLists][N];
    int sizes[kLists] = {};
    for (int32_t row : rows) {
      const int key = rowKey(row);
      if (key < 0)
        continue;
      const int list = N == 1 ? 0 : key;
      batches[list][sizes[list]++] = row;
      if (sizes[list] == N) {
        sizes[list] = 0;
        fit(batches[list], N, key);
      }
    }
    if constexpr (N > 1) {
      for (int key = 0; key < kKeys; ++key)
        if (sizes[key] > 0)
          fit(batches[key], sizes[key], key);
    }
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev

#endif
