#ifndef RecoTracker_MkFitAlpaka_interface_cands_CandsSoA_h
#define RecoTracker_MkFitAlpaka_interface_cands_CandsSoA_h

// Fixed-capacity EventOfCombCandidates / CombCandidate storage; overflows are counted in the SoA scalars. Rows: seed s;
// slot s * kSlotsPerSeed + buf * kMaxCandsPerSeed + ic (best short: kBestShortSlot); HoT pool: hotRow().

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include <alpaka/alpaka.hpp>

#include "DataFormats/SoATemplate/interface/SoALayout.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/CandTypes.h"

namespace mkfitdev {

  constexpr int kSlotsPerSeed = 2 * kMaxCandsPerSeed + 1;
  constexpr int kBestShortSlot = 2 * kMaxCandsPerSeed;

  GENERATE_SOA_LAYOUT(SeedCandsSoALayout,
                      SOA_COLUMN(int32_t, nCands),         // live candidates in buffer curBuf
                      SOA_COLUMN(int8_t, curBuf),          // 0/1: which half of the slot range is current
                      SOA_COLUMN(int8_t, state),           // SeedState
                      SOA_COLUMN(int16_t, pickupLayer),    // CombCandidate::m_pickup_layer
                      SOA_COLUMN(int16_t, region),         // eta region = index into per-region step tables
                      SOA_COLUMN(int32_t, nHots),          // used HoT nodes
                      SOA_COLUMN(int32_t, hotExt),         // extension slot of the HoT pool, -1 = none
                      SOA_COLUMN(CandBook, bestShort),     // m_best_short_cand bookkeeping; state in kBestShortSlot
                      SOA_COLUMN(int8_t, bestShortValid),  // m_best_short_cand.combCandidate() != nullptr
                      SOA_COLUMN(int16_t, lastHitIdxBeforeBkw),  // CombCandidate::m_lastHitIdx_before_bkwsearch
                      SOA_COLUMN(int16_t, nInsideMinusOneBeforeBkw),
                      SOA_COLUMN(int16_t, nTailMinusOneBeforeBkw),
                      SOA_COLUMN(uint32_t, overflowBits),  // CandOverflow bits set for this seed
                      // backward-search gate (EventOfCombCandidates m_pre_bkw_cands, m_bkw_min_pixel_layers)
                      SOA_COLUMN(CandBook, preBkwBook),
                      SOA_COLUMN(CandState, preBkwState),
                      SOA_COLUMN(int32_t, bkwMinPixLayers),
                      SOA_SCALAR(int32_t, hotsPerSeed),  // HoT nodes a seed can hold: home + extension rows
                      SOA_SCALAR(int32_t, hotsHome),     // HoT pool home rows per seed row
                      SOA_SCALAR(int32_t, hotExtSlots),  // extension slots of the HoT pool
                      SOA_SCALAR(uint32_t, nHotExt),  // extension slots asked for (more than hotExtSlots: some refused)
                      SOA_SCALAR(uint32_t, nOverflowHots))

  GENERATE_SOA_LAYOUT(CandSlotsSoALayout, SOA_COLUMN(CandBook, book), SOA_COLUMN(CandState, state))

  GENERATE_SOA_LAYOUT(CandHotsSoALayout, SOA_COLUMN(HoTNode, node))

  using SeedCandsSoA = SeedCandsSoALayout<>;
  using CandSlotsSoA = CandSlotsSoALayout<>;
  using CandHotsSoA = CandHotsSoALayout<>;

  // Row helpers
  ALPAKA_FN_HOST_ACC inline constexpr int candSlotRow(int seed, int buf, int ic) {
    return seed * kSlotsPerSeed + buf * kMaxCandsPerSeed + ic;
  }
  ALPAKA_FN_HOST_ACC inline constexpr int bestShortRow(int seed) { return seed * kSlotsPerSeed + kBestShortSlot; }
  // HoT pool rows: the home rows of the seed rows (home per seed row), then the extension slots (perSeed - home rows
  // each). Node n of seed s: home row n below home, else row n - home of its extension slot ext.
  ALPAKA_FN_HOST_ACC inline constexpr int hotRow(int seed, int n, int ext, int seedRows, int home, int perSeed) {
    return n < home ? seed * home + n : seedRows * home + ext * (perSeed - home) + (n - home);
  }
  // ... of node n of seed s (n below the seed's capacity), from the seed rows of the HoT pool (SeedCandsSoA view)
  template <typename TSeedsView>
  ALPAKA_FN_HOST_ACC inline int hotNodeRow(TSeedsView seeds, int s, int n) {
    return hotRow(s, n, seeds.hotExt(s), seeds.metadata().size(), seeds.hotsHome(), seeds.hotsPerSeed());
  }
  // HoT pool dimensions (the SeedCandsSoA scalars hotsPerSeed, hotsHome, hotExtSlots)
  struct HotPoolLayout {
    int perSeed;   // nodes a seed can hold
    int home;      // home rows per seed row
    int extSlots;  // extension slots of perSeed - home rows
  };
  ALPAKA_FN_HOST_ACC inline constexpr int hotPoolRows(int seedRows, HotPoolLayout const& pool) {
    return seedRows * pool.home + pool.extSlots * (pool.perSeed - pool.home);
  }
  // The pools that the seeds of an event share are sized for at least this many seeds: one seed in a dense region needs
  // many times the average share.
  constexpr int kMinPoolSeeds = 512;
  constexpr int poolSeeds(int nSeeds) { return std::max(nSeeds, kMinPoolSeeds); }
  inline int hotExtensionSlots(int nSeeds, double slotsPerSeed) {
    return std::min(nSeeds, int(std::ceil(poolSeeds(nSeeds) * slotsPerSeed)));
  }

}  // namespace mkfitdev

#endif
