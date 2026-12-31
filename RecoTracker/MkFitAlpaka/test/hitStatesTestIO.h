#ifndef RecoTracker_MkFitAlpaka_test_hitStatesTestIO_h
#define RecoTracker_MkFitAlpaka_test_hitStatesTestIO_h

// Event format shared by the MkFitCore reference of the final fit's per-hit states (testHitStatesMkFitCoreRef.cpp) and
// the port comparator (alpaka/testHitStates.dev.cc): the device ES made by fillESDataHost from the synthetic tracker,
// the hits as HitSoA rows (pixel wrapper first), the input tracks as TrackSoA fields, and MkFitCore's fitted tracks
// with their per-hit states.

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "RecoTracker/MkFitAlpaka/interface/es/ESData.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackSoA.h"
#include "RecoTracker/MkFitCore/interface/HitStateOnTrack.h"

namespace mkfitdev::hitstatestest {

  constexpr uint32_t kMagic = 0x48535453;

  struct HitRec {
    float x, y, z;
    float err[6];  // SMatrixSym33, packed lower triangle
    uint32_t packed;
    int32_t layer;
  };

  struct TrackRec {
    float par[6];
    float err[21];
    float chi2;
    int32_t charge;
    int32_t label;
    int32_t nTotalHits;
    int32_t nFoundHits;
    HitOnTrack hot[kMaxTrkHits];
  };

  // MkFitCore's fit of one track: the track after the fit, its smoothed per-hit states and the forward updated and
  // backward predicted states they combine (FinalFitHitStates validate)
  struct RefRec {
    TrackRec out;
    mkfit::HitStateOnTrack smoothed[kMaxTrkHits];
    mkfit::HitStateOnTrack fwd[kMaxTrkHits];
    mkfit::HitStateOnTrack bwd[kMaxTrkHits];
  };

  struct FitEvent {
    std::vector<std::vector<std::byte>> esBlobs;  // layers, modules, detIdMap, material buffers
    std::vector<int32_t> esRows;
    ESConfig config;
    ESSizes sizes;
    int32_t nPixel = 0;
    std::vector<HitRec> hits;
    std::vector<TrackRec> in;
    std::vector<RefRec> ref;
  };

  namespace detail {
    template <typename T>
    bool put(FILE* f, const T& v) {
      return std::fwrite(&v, sizeof(T), 1, f) == 1;
    }
    template <typename T>
    bool get(FILE* f, T& v) {
      return std::fread(&v, sizeof(T), 1, f) == 1;
    }
    template <typename T>
    bool putVec(FILE* f, const std::vector<T>& v) {
      const int64_t n = v.size();
      return put(f, n) && std::fwrite(v.data(), sizeof(T), n, f) == size_t(n);
    }
    template <typename T>
    bool getVec(FILE* f, std::vector<T>& v) {
      int64_t n = 0;
      if (!get(f, n) || n < 0)
        return false;
      v.resize(n);
      return std::fread(v.data(), sizeof(T), n, f) == size_t(n);
    }
  }  // namespace detail

  inline bool writeFile(const std::string& path, const FitEvent& ev) {
    using namespace detail;
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f)
      return false;
    bool ok = put(f, kMagic) && putVec(f, ev.esRows) && put(f, int32_t(ev.esBlobs.size()));
    for (auto const& blob : ev.esBlobs)
      ok = ok && putVec(f, blob);
    ok = ok && put(f, ev.config) && put(f, ev.sizes) && put(f, ev.nPixel) && putVec(f, ev.hits) && putVec(f, ev.in) &&
         putVec(f, ev.ref);
    return std::fclose(f) == 0 && ok;
  }

  inline bool readFile(const std::string& path, FitEvent& ev) {
    using namespace detail;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f)
      return false;
    uint32_t magic = 0;
    int32_t nBlobs = 0;
    bool ok = get(f, magic) && magic == kMagic && getVec(f, ev.esRows) && get(f, nBlobs) && nBlobs >= 0;
    ev.esBlobs.resize(ok ? nBlobs : 0);
    for (auto& blob : ev.esBlobs)
      ok = ok && getVec(f, blob);
    ok = ok && get(f, ev.config) && get(f, ev.sizes) && get(f, ev.nPixel) && getVec(f, ev.hits) && getVec(f, ev.in) &&
         getVec(f, ev.ref);
    std::fclose(f);
    return ok;
  }

}  // namespace mkfitdev::hitstatestest

#endif
