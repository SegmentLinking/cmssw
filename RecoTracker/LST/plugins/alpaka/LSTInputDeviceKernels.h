#ifndef RecoTracker_LST_plugins_alpaka_LSTInputDeviceKernels_h
#define RecoTracker_LST_plugins_alpaka_LSTInputDeviceKernels_h

#include <cstdint>

#include <Eigen/Core>  // before the SoA headers with Eigen columns

#include "DataFormats/TrackSoA/interface/TracksSoA.h"
#include "DataFormats/TrackingRecHitSoA/interface/Phase2OTRecHitsSoA.h"
#include "DataFormats/TrackingRecHitSoA/interface/TrackingRecHitsSoA.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "RecoLocalTracker/Phase2TrackerRecHits/interface/Phase2OTModuleParamsHost.h"
#include "RecoTracker/LST/interface/LSTSeedFitModulesHost.h"
#include "RecoTracker/LSTCore/interface/Common.h"
#include "RecoTracker/LSTCore/interface/LSTInputSoA.h"
#include "RecoTracker/LSTCore/interface/OTHitCovariance.h"
#include "RecoTracker/LSTCore/interface/PixelSegmentParameters.h"
#include "RecoTracker/LSTCore/interface/SeedStateFitTypes.h"

namespace lstInputDevice {

  using ::lst::FitHit;
  using ::lst::FittedState;

  // A pixel track is fitted with the largest even size (4 to 10 hits) not above its hit count, its hits taken with a
  // uniform stride that keeps the first and last. Even sizes only: each fit kernel costs GPU time. Tracks with fewer
  // than kMinFitHits hits are not fitted.
  constexpr uint32_t kNumFitSizes = 4;
  constexpr uint32_t kMinFitHits = 4;
  constexpr uint32_t kMaxFitHits = 10;
  // pixel-track hit counts are 8-bit columns
  constexpr uint32_t kMaxTrackHits = 255;

  // One list of tracks per fit size, the smallest first
  constexpr uint32_t kNumFitLists = kNumFitSizes;
  // Precondition, unchecked at run time: nFit is a fit size (even, kMinFitHits to kMaxFitHits).
  ALPAKA_FN_HOST_ACC constexpr uint32_t fitList(uint32_t nFit) { return (nFit - kMinFitHits) / 2; }
  static_assert(kMaxFitHits == kMinFitHits + 2 * (kNumFitSizes - 1),
                "the fit sizes are kNumFitSizes even numbers from kMinFitHits");
  static_assert(fitList(kMinFitHits) == 0 && fitList(kMaxFitHits) == kNumFitSizes - 1,
                "the lists of the full fits are 0 to kNumFitSizes - 1");

  constexpr bool fitListsHaveNoGaps() {
    uint32_t list = 0;
    for (uint32_t n = kMinFitHits; n <= kMaxFitHits; n += 2) {
      if (fitList(n) != list++)
        return false;
    }
    return list == kNumFitSizes;
  }
  static_assert(fitListsHaveNoGaps(), "fitList maps the fit sizes to 0 to kNumFitSizes - 1 without gaps");

  struct FitInput {
    FitHit hits[kMaxFitHits];
  };

  // The pLS of one pixel track from its fitted state, and its hit slots in the LST input.
  struct PixelSegmentCandidate {
    int8_t pixelType;  // lst::PixelType; kInvalid: no pLS
    int8_t charge;
    uint8_t nHits;
    uint8_t nSlots;  // pLS hit slots
    uint8_t hitDetBits;
    uint8_t pcaStatus;  // lst::PixelSegmentClosestApproach::Status
    int32_t superbin;
    float ptIn, ptErr, px, py, pz, etaErr, eta, phi, deltaPhi;
    ::lst::PixelSegmentKinematics kinematics;
    uint32_t slotDetId[::lst::kMaxPLSHitsInHitsSoA];
    uint16_t slotClusterSize[::lst::kMaxPLSHitsInHitsSoA];
    uint32_t slotHitIndex[::lst::kMaxPLSHitsInHitsSoA];
  };

  struct Settings {
    float beamSpotX, beamSpotY, beamSpotZ;
    float ptCut;
    float bField;           // GeV/cm, 1 / MagneticField::inverseBzAtOriginInGeV()
    uint32_t nPixelHits;    // pixel-track hit indices below this are pixel hits, then the CA's OT hits
    uint32_t nCAOTModules;  // OT modules of the CA (caModuleStart has nCAOTModules + 1 entries)
  };

  struct Totals {
    uint32_t nSeeds, nSegments, nSegmentHits;
  };

  // list sizes, and counters of the fit outcomes and of the closest-approach failures
  struct Counters {
    uint32_t listSize[kNumFitLists];
    uint32_t nNotFitted, nNonFinite, nChargeMismatch, nNonPositiveVariance;
    uint32_t nPCANotConverged, nPCANonFinite;
  };

}  // namespace lstInputDevice

namespace ALPAKA_ACCELERATOR_NAMESPACE::lstInputDevice {

  using ::lstInputDevice::Counters;
  using ::lstInputDevice::FitInput;
  using ::lstInputDevice::FittedState;
  using ::lstInputDevice::PixelSegmentCandidate;
  using ::lstInputDevice::Settings;
  using ::lstInputDevice::Totals;

  // Per pixel track: the hits of its fit, its pLS hit slots and its entry in the list of its fit size.
  // The OT hit caIndex of CA module m is the OT rechit caRecHitStart[m] + caIndex - caModuleStart[m]. counters must be
  // zero.
  void prepareTracks(Queue& queue,
                     ::reco::TrackBlocksConstView tracks,
                     uint32_t nTracks,
                     int32_t const* edmIndex,
                     ::reco::TrackingRecHitConstView pixelHits,
                     uint32_t const* caModuleStart,
                     uint32_t const* caRecHitStart,
                     ::reco::Phase2OTRecHitsConstView otRecHits,
                     Phase2OTModuleParamsSoA::ConstView otModules,
                     ::lst::LSTSeedFitModulesConstView pixelModules,
                     Settings const& settings,
                     FitInput* inputs,
                     PixelSegmentCandidate* candidates,
                     FittedState* states,
                     uint32_t* lists,
                     Counters* counters);

  // The Broken Line Fit of the tracks in list fitList(N), one instantiation per fit size.
  template <uint32_t N>
  void fitTracks(Queue& queue,
                 uint32_t nTracks,
                 FitInput const* inputs,
                 float bField,
                 uint32_t const* lists,
                 Counters* counters,
                 FittedState* states);

  void fitAllTracks(Queue& queue,
                    uint32_t nTracks,
                    FitInput const* inputs,
                    float bField,
                    uint32_t const* lists,
                    Counters* counters,
                    FittedState* states);

  // Per track with a full state of status kOk: the closest approach to the beam line and the pLS.
  void makePixelSegments(Queue& queue,
                         ::reco::TrackBlocksConstView tracks,
                         uint32_t nTracks,
                         Settings const& settings,
                         FittedState const* states,
                         PixelSegmentCandidate* candidates,
                         Counters* counters);

  void indexPixelSegments(Queue& queue,
                          FittedState const* states,
                          PixelSegmentCandidate const* candidates,
                          uint32_t nTracks,
                          uint32_t* seedIndex,
                          uint32_t* segmentIndex,
                          uint32_t* hitOffset,
                          Totals* totals);

  // the LST input: every OT rechit, then the pLS and their hits
  void fillLSTInput(Queue& queue,
                    ::lst::LSTInputView input,
                    ::reco::Phase2OTRecHitsConstView otRecHits,
                    Phase2OTModuleParamsSoA::ConstView otModules,
                    uint32_t nOTHits,
                    PixelSegmentCandidate const* candidates,
                    uint32_t nTracks,
                    uint32_t const* seedIndex,
                    uint32_t const* segmentIndex,
                    uint32_t const* hitOffset);

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lstInputDevice

#endif
