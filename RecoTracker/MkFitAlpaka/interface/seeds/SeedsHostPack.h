#ifndef RecoTracker_MkFitAlpaka_interface_seeds_SeedsHostPack_h
#define RecoTracker_MkFitAlpaka_interface_seeds_SeedsHostPack_h

// HOST-ONLY: MkFitCore seeds (MkFitSeedWrapper::seeds(), the mkfit::TrackVec MkFitSeedConverter makes) -> device seed
// table rows, and the phase2:1 partitioner limits from the ES layer table. Do not include from device code.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <span>

#include "FWCore/Utilities/interface/Exception.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESLayouts.h"
#include "RecoTracker/MkFitAlpaka/interface/seeds/SeedSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackSoA.h"
#include "RecoTracker/MkFitCore/interface/Hit.h"
#include "RecoTracker/MkFitCore/interface/Track.h"

namespace mkfitdev {

  static_assert(kStatusNSeedHitBits == mkfit::Track::Status::kNSeedHitBits);
  static_assert(kStatusMaxSeedHits == mkfit::Track::Status::kMaxSeedHits);

  // MkSeedPartitioners-phase2.cc:10-46 (layer ids and merged mono/stereo limits)
  inline SeedPartitionLimits seedPartitionLimits(LayerInfoSoA::ConstView layers) {
    constexpr int tecp1l_id = 28, tecp1u_id = 29, tecp2l_id = 30, tecp2u_id = 31;
    constexpr int tecn1l_id = 50, tecn1u_id = 51, tecn2l_id = 52, tecntu_id = 53;
    SeedPartitionLimits limits;
    limits.tecp1_rin = std::min(layers[tecp1l_id].rin(), layers[tecp1u_id].rin());
    limits.tecp1_rout = std::max(layers[tecp1l_id].rout(), layers[tecp1u_id].rout());
    limits.tecp1_zmin = std::min(layers[tecp1l_id].zmin(), layers[tecp1u_id].zmin());
    limits.tecp2_rin = std::min(layers[tecp2l_id].rin(), layers[tecp2u_id].rin());
    limits.tecp2_zmax = std::max(layers[tecp2l_id].zmax(), layers[tecp2u_id].zmax());
    limits.tecn1_rin = std::min(layers[tecn1l_id].rin(), layers[tecn1u_id].rin());
    limits.tecn1_rout = std::max(layers[tecn1l_id].rout(), layers[tecn1u_id].rout());
    limits.tecn1_zmax = std::max(layers[tecn1l_id].zmax(), layers[tecn1u_id].zmax());
    limits.tecn2_rin = std::min(layers[tecn2l_id].rin(), layers[tecntu_id].rin());
    limits.tecn2_zmin = std::min(layers[tecn2l_id].zmin(), layers[tecntu_id].zmin());
    return limits;
  }

  // The state of a seed as TrackState holds it (CCS parameters and errors, charge), taken from its TrajectorySeed.
  struct SeedTrackState {
    TrackParams params;
    TrackErrors errors;
    int16_t charge;
  };

  // Fills rows [0, nSeeds) and the scalars, the states from states (one per seed of in), not from the mkfit::Track
  // errors. Seeds with more than kMaxSeedHits hits are truncated and counted; the last hit is kept, since the search
  // starts from its layer and the state is on its surface.
  inline void packSeeds(mkfit::TrackVec const& in, std::span<const SeedTrackState> states, SeedSoAView seeds) {
    if (states.size() != in.size())
      throw cms::Exception("LogicError") << "packSeeds: " << states.size() << " states for " << in.size() << " seeds";
    const int cap = seeds.metadata().size();
    const int nSeeds = std::min<int>(in.size(), cap);
    int nOverflow = 0;
    for (int i = 0; i < nSeeds; ++i) {
      const mkfit::Track& track = in[i];
      seeds[i].params() = states[i].params;
      seeds[i].errors() = states[i].errors;
      seeds[i].charge() = states[i].charge;
      seeds[i].label() = track.label();
      seeds[i].chi2() = track.chi2();
      const auto status = track.getStatus();
      uint32_t statusBits;
      std::memcpy(&statusBits, &status, sizeof(statusBits));
      seeds[i].status() = statusBits;
      const int nTot = track.nTotalHits();
      const int nh = std::min(nTot, kMaxSeedHits);
      const bool truncated = nTot > kMaxSeedHits;
      if (truncated)
        ++nOverflow;
      seeds[i].nHits() = nh;
      for (int ihit = 0; ihit < nh; ++ihit) {
        const mkfit::HitOnTrack hot = track.getHitOnTrack(truncated && ihit == nh - 1 ? nTot - 1 : ihit);
        seeds[i].hits().hot[ihit].index = hot.index;
        seeds[i].hits().hot[ihit].layer = hot.layer;
      }
    }
    seeds.nSeeds() = nSeeds;
    seeds.nKept() = 0;
    for (int region = 0; region < kNSeedRegions; ++region) {
      seeds.regionEnd().v[region] = 0;
      seeds.minLastLayer().v[region] = kNoMinLastLayer;  // MkBuilder::begin_event initial values
      seeds.maxLastLayer().v[region] = 0;
    }
    seeds.nOverflowHits() = nOverflow + (int(in.size()) - nSeeds);
    seeds.nBadErrors() = 0;
    seeds.nBadHits() = 0;
  }

}  // namespace mkfitdev

#endif
