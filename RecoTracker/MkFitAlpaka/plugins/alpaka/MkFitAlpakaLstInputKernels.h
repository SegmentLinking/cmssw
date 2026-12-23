#ifndef RecoTracker_MkFitAlpaka_plugins_alpaka_MkFitAlpakaLstInputKernels_h
#define RecoTracker_MkFitAlpaka_plugins_alpaka_MkFitAlpakaLstInputKernels_h

// LST's input device collection built on the device: the OT hits from the device OT rechit SoA, the pLS from the device
// fit of the pixel-track hits (the host pixel seed creator emulated, then the state at the beam-line PCA).
#include <cstdint>

#include <Eigen/Core>  // before any SoA header (Eigen columns of TracksSoA)

#include "DataFormats/TrackSoA/interface/TracksSoA.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "RecoTracker/LSTCore/interface/Common.h"
#include "RecoTracker/LSTCore/interface/LSTInputSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESLayouts.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/HitSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/othits/OTRecHitSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/seeds/alpaka/LstSeedFit.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackSoA.h"

namespace mkfitdev::lstin {

  constexpr uint32_t kNoKey = 0xffffffffu;
  constexpr int kMaxTrackHits = 255;  // nHits is uint8 in the LST pLS; longer tracks are counted and dropped
  // hits stored per pLS: the first three and the last one
  constexpr int kPLSHits = ::lst::kMaxPLSHitsInHitsSoA;
  constexpr uint32_t kScanChunk = 256;  // tracks per chunk of the pLS index scan

  struct Params {
    float ptCut;
    float bsx, bsy, bsz;
    uint32_t nPixelSoA;  // pixel rechits of the pixel tracks: hit indices >= nPixelSoA are OT rechits
    uint32_t nOTSoA;     // OT rechits of the pixel tracks
    uint32_t nOT;        // legacy OT hits = rows [0, nOT) of the LST hits block
    uint32_t nPixKeys;   // size of the pixel SoA-row -> legacy cluster key map
    int minQuality;      // pixelTrack::Quality of the pixel tracks kept (as hltPhase2PixelTracks)
  };

  // per pixel track: its LST pLS (scratch, one row per SoA track)
  struct PLS {
    int32_t pass;  // 1: becomes a pLS (quality, finite, pt cut); 0: dropped
    int32_t charge;
    int32_t superbin;
    int32_t seedIdx;  // the edm pixel track index
    uint8_t nHits;    // all hits of the track (= see_hitIdx size of the host seed)
    uint8_t nToSoA;
    uint8_t hitDetBits;
    int8_t isQuad;
    int8_t pixelType;
    float ptIn, ptErr, px, py, pz, etaErr, eta, phi, deltaPhi;
    float x[kPLSHits], y[kPLSHits], z[kPLSHits];
    uint32_t detid[kPLSHits];
    uint16_t clust[kPLSHits];
    uint32_t idx[kPLSHits];
  };

  // device counters (counts[]), followed by the chunk sums of the scan
  enum LstInputCount : int {
    kCountPLS = 0,      // pLS before the LST cap
    kCountHitsIT,       // inner-tracker hits of the pLS
    kCountBadHitCount,  // tight tracks with more than kMaxTrackHits or fewer than three hits
    kCountNoLegacyKey,  // hits without a legacy key
    kCountNotFinite,    // tracks failing the finite check
    kCountTooManyHits,  // fit inputs not built: more than kMaxPixSeedHits hits (no pLS)
    kCountNoRow,        // fit inputs not built: a hit without a key or beyond the mkFit hit rows (no pLS)
    kCountNoLayer,      // fit inputs not built: a hit without an mkFit layer (no pLS)
    kCountIndexed,      // pixel tracks numbered on the device (launchPixelTrackIndex; = the pixel-track count)
    kNCounts
  };

}  // namespace mkfitdev::lstin

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::lstin {
  using ::mkfitdev::lstin::Params;
  using ::mkfitdev::lstin::PLS;

  // per tight pixel track (t < maxTracks; seedOfTrack[t] = its edm index, -1: none) the inputs of fitPixelSeeds: its
  // hits as (mkFit layer, hit index) in radius order (SeedGeneratorFromProtoTracksEDProducer), the region origin and pT
  void launchPixSeedIn(Queue& queue,
                       ::reco::TrackBlocksConstView tracks,
                       uint32_t maxTracks,
                       uint32_t const* pixKey,
                       uint32_t const* otKey,
                       int32_t const* seedOfTrack,
                       Params p,
                       ::mkfitdev::HitSoAConstView mkHits,
                       ::mkfitdev::lstseeds::PixSeedIn* out,
                       uint32_t* counts);

  // per EDM pixel track (row seedOfTrack[t]) the device creator's state on the last hit and its seed hits, for the build
  // module and the seed hand-off; rows of failed or absent tracks keep charge 0. nTracks = nStates (the pixel-track
  // count: the range of the LST pixel seed index, read by the seed hand-off; also for maxTracks = 0)
  void launchPixSeedStates(Queue& queue,
                           ::mkfitdev::TrackSoAView states,
                           int32_t nStates,
                           uint32_t maxTracks,
                           int32_t const* seedOfTrack,
                           ::mkfitdev::lstseeds::PixSeedOut const* kf,
                           ::mkfitdev::lstseeds::PixSeedIn const* in);

  // the pixel-track counts without the legacy pixel tracks: counts[0] = the SoA's nTracks (at most capacity), counts[1]
  // += the tracks PixelTrackProducerFromSoAAlpaka converts (quality >= minQuality and a finite converted track; its
  // minNumberOfHits <= 3, minNumberOfPixelHits 0 and no requireQuadsFromConsecutiveLayers)
  void launchPixelTrackCount(
      Queue& queue, ::reco::TrackBlocksConstView tracks, uint32_t capacity, int minQuality, uint32_t* counts);

  // the legacy pixel-track index of every SoA track t < nT without the legacy collection: seedOf[t] = the rank of the
  // track in descending pT among the converted ones (PixelTrackProducerFromSoAAlpaka's sort; equal pT by SoA index, where
  // std::sort leaves the order unspecified: such pairs can be swapped w.r.t. the legacy collection; the device consumers
  // use the index only as a label), -1 for the others; *nSelected = their number. scratch: pixelTrackIndexScratchSize(nT)
  // device words
  uint32_t pixelTrackIndexScratchSize(uint32_t nT);
  void launchPixelTrackIndex(Queue& queue,
                             ::reco::TrackBlocksConstView tracks,
                             uint32_t nT,
                             int minQuality,
                             int32_t* seedOf,
                             uint32_t* scratch,
                             uint32_t* nSelected);

  // pass 1: per-track pLS + a deterministic scan (pLS index and pseudo-hit offset per track); counts on the device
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
                 ::mkfitdev::lstseeds::PixSeedOut const* kf);

  // pass 1 for generic pixel seeds instead of the pixel tracks: seed row e of `seeds` (TrackSoA: hits as (mkFit layer,
  // cluster key) inside-out, the state on the last hit; charge 0 = no seed) -> the creator's output in kf[e] (+ the
  // beam-line PCA, pcaPixelSeeds), then its pLS (seedIdx = e) as KernelPLSCompute, and the scan; counts as launchPLS.
  // plsStates (nPls rows, 0: none): per row the state the pLS starts from instead of the row's own (charge 0: the own)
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
                             uint32_t* counts);

  // pass 2: the OT hits from the device OT rechit SoA (rows [0, nOT) = SoA rows = cluster keys), then the pLS rows and
  // their pseudo-hits
  void launchFillSoA(Queue& queue,
                     ::lst::LSTInputView out,
                     uint32_t maxTracks,
                     uint32_t nPLSCap,
                     ::mkfitdev::OTRecHitSoA::ConstView ot,
                     Params p,
                     PLS const* scratch,
                     uint32_t const* pIdx,
                     uint32_t const* hOff);

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::lstin

#endif
