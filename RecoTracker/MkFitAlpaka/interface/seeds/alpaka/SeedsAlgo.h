#ifndef RecoTracker_MkFitAlpaka_interface_seeds_alpaka_SeedsAlgo_h
#define RecoTracker_MkFitAlpaka_interface_seeds_alpaka_SeedsAlgo_h

// Exported entry points of the device seed import / best-candidate export (src/alpaka/Seeds.dev.cc).
// Everything is enqueued on 'queue'; nothing synchronises.

#include <cstdint>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/CandsSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/cands/DupCleanParams.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/EventOfHitsSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/HitSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/seeds/SeedSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackSoA.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::seeds {

  // seed_post_cleaning + import_seeds + insertSeed: 'seeds' rows [0, nSeeds) hold the input (capacity = its rows);
  // writes the import results and the initial CombCandidate rows [0, nKept) (cands capacity >= seeds'; hotPool).
  // hits, layers = the device EventOfHits the seed hits point into: a seed with a hit that is not in it is rejected.
  // presorted: the input order is kept within each region (MkBuilder::import_seeds with seeds_sorted, after the seed
  // cleaner), instead of the phi-eta binnor order.
  void importSeeds(Queue& queue,
                   ::mkfitdev::SeedSoAView seeds,
                   int32_t capacity,
                   ::mkfitdev::SeedPartitionLimits const& limits,
                   ::mkfitdev::SeedCandsSoA::View seedCands,
                   ::mkfitdev::CandSlotsSoA::View slots,
                   ::mkfitdev::CandHotsSoA::View hots,
                   ::mkfitdev::HotPoolLayout const& hotPool,
                   ::mkfitdev::HitSoA::ConstView hits,
                   ::mkfitdev::LayerSoA::ConstView layers,
                   bool presorted = false);

  // export_best_comb_cands(remove_missing_hits = true): front candidate of every seed row s < *nSeedsDev (device) with
  // candidates, in seed order; brokenChains (optional, device) counts exported inconsistent HoT chains, must stay 0.
  void exportBestCands(Queue& queue,
                       ::mkfitdev::SeedCandsSoA::ConstView seedCands,
                       ::mkfitdev::CandSlotsSoA::ConstView slots,
                       ::mkfitdev::CandHotsSoA::ConstView hots,
                       int32_t const* nSeedsDev,
                       int32_t capacity,
                       ::mkfitdev::TrackSoAView out,
                       uint32_t* brokenChains = nullptr);

  // Chain tail of the build module, NO filter or repack (the engine owns them): export -> dupClean -> export_tracks;
  // rows s >= *nSeedsDev are never read. 'exported' gets the export before the cleaner (not written without
  // removeDuplicates), 'out' the final tracks.
  void exportAndClean(Queue& queue,
                      ::mkfitdev::SeedCandsSoA::ConstView seedCands,
                      ::mkfitdev::CandSlotsSoA::ConstView slots,
                      ::mkfitdev::CandHotsSoA::ConstView hots,
                      int32_t const* nSeedsDev,
                      int32_t capacity,
                      bool removeDuplicates,
                      ::mkfitdev::clean::DupCleanParams const& dupClean,
                      ::mkfitdev::TrackSoAView exported,
                      ::mkfitdev::TrackSoAView out,
                      uint32_t* brokenChains = nullptr);

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::seeds

#endif
