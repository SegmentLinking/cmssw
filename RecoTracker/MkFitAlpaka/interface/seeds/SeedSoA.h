#ifndef RecoTracker_MkFitAlpaka_interface_seeds_SeedSoA_h
#define RecoTracker_MkFitAlpaka_interface_seeds_SeedSoA_h

// Device seed table of the mkFit LST step, one row per input seed in input order, with the device seed import's results
// (seed_post_cleaning, MkBuilder::import_seeds): pos = import position (-1: removed), order[p] = input row imported at
// p < nKept, regionEnd = cumulative m_seedEtaSeparators, min/maxLastLayer -1 if none, nOverflowHits = truncated seeds.

#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

#include <alpaka/alpaka.hpp>

#include "DataFormats/SoATemplate/interface/SoALayout.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackSoA.h"

namespace mkfitdev {

  // Hit-list capacity of a seed row. LST seeds carry the pixel hits and both hits of every OT mini-doublet.
  // Longer seeds are truncated and counted.
  constexpr int kMaxSeedHits = 32;
  // IterationConfig of the LST step: m_n_regions = 5 (TrackerInfo::EtaRegion).
  constexpr int kNSeedRegions = 5;
  // MkBuilder::begin_event's start value of m_seedMinLastLayer (no seed in the region)
  constexpr int kNoMinLastLayer = 9999;

  struct SeedHits {
    HitOnTrack hot[kMaxSeedHits];
  };
  struct SeedRegionInts {
    int32_t v[kNSeedRegions];
  };

  GENERATE_SOA_LAYOUT(SeedLayout,
                      SOA_COLUMN(TrackParams, params),
                      SOA_COLUMN(TrackErrors, errors),
                      SOA_COLUMN(int16_t, charge),
                      SOA_COLUMN(int32_t, label),
                      SOA_COLUMN(float, chi2),
                      SOA_COLUMN(uint32_t, status),  // Track::Status bits (memcpy of getStatus())
                      SOA_COLUMN(int16_t, nHits),    // nTotalHits() (seeds carry no holes)
                      SOA_COLUMN(SeedHits, hits),
                      SOA_COLUMN(int8_t, silly),
                      SOA_COLUMN(int8_t, region),
                      SOA_COLUMN(uint32_t, key),
                      SOA_COLUMN(int32_t, cleanIdx),
                      SOA_COLUMN(int32_t, pos),
                      SOA_COLUMN(int32_t, order),
                      SOA_SCALAR(int32_t, nSeeds),
                      SOA_SCALAR(int32_t, nKept),
                      SOA_SCALAR(SeedRegionInts, regionEnd),
                      SOA_SCALAR(SeedRegionInts, minLastLayer),
                      SOA_SCALAR(SeedRegionInts, maxLastLayer),
                      SOA_SCALAR(int32_t, nOverflowHits))

  using SeedSoA = SeedLayout<>;
  using SeedSoAView = SeedSoA::View;
  using SeedSoAConstView = SeedSoA::ConstView;

  // Track::Status bit positions (GCC little-endian bit-field allocation of TrackBase::Status, Track.h), checked against
  // mkfit::Track::Status by testMkFitAlpakaSeedStatus.
  constexpr uint32_t kStatusDuplicateShift = 6, kStatusDuplicateMask = 0x1u;
  constexpr uint32_t kStatusAlgorithmShift = 7, kStatusAlgorithmMask = 0x3Fu;
  // n_seed_hits width = Track::Status::kNSeedHitBits (static_assert in SeedsHostPack.h, the host side).
  constexpr int kStatusNSeedHitBits = 6;
  constexpr uint32_t kStatusNSeedHitsShift = 21, kStatusNSeedHitsMask = (1u << kStatusNSeedHitBits) - 1u;
  constexpr uint32_t kStatusEtaRegionShift = kStatusNSeedHitsShift + kStatusNSeedHitBits, kStatusEtaRegionMask = 0x7u;
  // Track::Status::kMaxSeedHits: setNSeedHits() stores longer seeds as this count.
  constexpr int kStatusMaxSeedHits = kStatusNSeedHitsMask;
  static_assert(kStatusMaxSeedHits <=
                std::numeric_limits<std::remove_cvref_t<decltype(std::declval<TrackSoAView>()[0].nSeedHits())>>::max());

  ALPAKA_FN_HOST_ACC inline uint32_t statusWithSeedHitsAndRegion(uint32_t status, int nSeedHits, int region) {
    status &= ~((kStatusNSeedHitsMask << kStatusNSeedHitsShift) | (kStatusEtaRegionMask << kStatusEtaRegionShift));
    const int nStored = nSeedHits < kStatusMaxSeedHits ? nSeedHits : kStatusMaxSeedHits;  // Track::setNSeedHits
    status |= uint32_t(nStored) << kStatusNSeedHitsShift;
    status |= (uint32_t(region) & kStatusEtaRegionMask) << kStatusEtaRegionShift;
    return status;
  }

  // Track::getNSeedHits()
  ALPAKA_FN_HOST_ACC inline int nSeedHitsOfStatus(uint32_t status) {
    return int((status >> kStatusNSeedHitsShift) & kStatusNSeedHitsMask);
  }

  // MkFitCore phase2:1 partitioner layer limits (MkSeedPartitioners-phase2.cc:28-46), computed once from TrackerInfo.
  struct SeedPartitionLimits {
    float tecp1_rin, tecp1_rout, tecp1_zmin, tecp2_rin, tecp2_zmax;
    float tecn1_rin, tecn1_rout, tecn1_zmax, tecn2_rin, tecn2_zmin;
  };

}  // namespace mkfitdev

#endif
