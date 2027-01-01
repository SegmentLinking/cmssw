#ifndef RecoTracker_LST_plugins_alpaka_LSTInputDeviceTrackFit_h
#define RecoTracker_LST_plugins_alpaka_LSTInputDeviceTrackFit_h

#include <Eigen/Core>  // before the SoA headers with Eigen columns

#include <cmath>
#include <cstdint>
#include <numbers>

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "RecoTracker/LST/interface/PixelSegmentClosestApproachFromPixelTrack.h"
#include "RecoTracker/LSTCore/interface/Common.h"
#include "RecoTracker/LSTCore/interface/OTHitCovariance.h"
#include "RecoTracker/LSTCore/interface/PixelSegmentParameters.h"
#include "RecoTracker/LSTCore/interface/SeedStateSoA.h"
#include "RecoTracker/LSTCore/interface/alpaka/SeedStateFit.h"

#include "LSTInputDeviceKernels.h"

// The per-track work of the device LST input: the fit of a pixel track, the checks of its state and its pLS.
namespace ALPAKA_ACCELERATOR_NAMESPACE::lstInputDevice {

  using ::lstInputDevice::FitHit;
  using ::lstInputDevice::kMaxFitHits;
  using ::lstInputDevice::kMaxTrackHits;
  using ::lstInputDevice::kMinFitHits;

  using ::ALPAKA_ACCELERATOR_NAMESPACE::lst::checkState;
  using ::ALPAKA_ACCELERATOR_NAMESPACE::lst::fitState;
  using ::ALPAKA_ACCELERATOR_NAMESPACE::lst::setUnfit;
  using ::lst::hitCovariance;

  struct TrackHit {
    FitHit fit;
    uint32_t index;  // pixel rechit or OT rechit row
    uint32_t detId;
    uint16_t clusterSize;
  };

  struct TrackPreparation {
    uint32_t nFit;  // hits of the full fit
  };

  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE constexpr bool isFitted(uint32_t nHits) {
    return nHits >= kMinFitHits && nHits <= kMaxTrackHits;
  }

  // the hit count of the full fit of a track of nHits hits: the largest even fit size not above nHits, 0 below the
  // smallest
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE constexpr uint32_t nFitHits(uint32_t nHits) {
    return nHits >= kMaxFitHits ? kMaxFitHits : (nHits < kMinFitHits ? 0 : nHits - nHits % 2);
  }

  static_assert(kMinFitHits % 2 == 0 && kMaxFitHits % 2 == 0 && kMinFitHits <= kMaxFitHits,
                "the fit sizes are the even numbers from kMinFitHits to kMaxFitHits");
  static_assert(::lstInputDevice::kNumFitSizes == (kMaxFitHits - kMinFitHits) / 2 + 1,
                "kNumFitSizes counts the even numbers from kMinFitHits to kMaxFitHits");
  static_assert(nFitHits(kMaxFitHits) == kMaxFitHits && nFitHits(kMinFitHits) == kMinFitHits &&
                    nFitHits(kMinFitHits - 1) == 0,
                "nFitHits at the ends of the set of fit sizes");

  constexpr bool fitSizesAreFixedPoints() {
    for (uint32_t n = kMinFitHits; n <= kMaxFitHits; n += 2)
      if (nFitHits(n) != n || (n + 1 <= kMaxFitHits && nFitHits(n + 1) != n))
        return false;
    return true;
  }
  static_assert(fitSizesAreFixedPoints(), "nFitHits maps each fit size, and the hit count above it, to the fit size");
  static_assert(nFitHits(kMaxFitHits + 1) == kMaxFitHits && nFitHits(kMaxTrackHits) == kMaxFitHits,
                "a track with more hits than kMaxFitHits is fitted with kMaxFitHits of them");

  // The positions of the nFit fitted hits of a track of nHits hits, inside out, as the pixel-track fit takes them
  // (RecoTracker/PixelSeeding/plugins/alpaka/BrokenLineFitKernels.h): a uniform stride, the last hit forced last.
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE void fitHitPositions(uint32_t nHits, uint32_t nFit, uint32_t* positions) {
    const float ratio = float(nHits) / float(nFit);
    const float increment = ratio > 1.f ? ratio : 1.f;
    float n = 0.f;
    for (uint32_t i = 0; i < nFit; ++i) {
      positions[i] = i + 1 == nFit ? nHits - 1 : static_cast<uint32_t>(int(n + 0.5f));
      n += increment;
    }
  }

  // Puts the hits of the full fit into input.hits and sets the pLS hit slots; a hit used by both is read once.
  template <typename Hits>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE TrackPreparation prepareTrack(
      Hits const& hits, uint32_t nHits, FitInput& input, PixelSegmentCandidate& candidate, FittedState& state) {
    TrackPreparation result{nFitHits(nHits)};
    uint32_t positions[kMaxFitHits];
    fitHitPositions(nHits, result.nFit, positions);

    const uint32_t nSlots = nHits < ::lst::kMaxPLSHitsInHitsSoA ? nHits : ::lst::kMaxPLSHitsInHitsSoA;
    auto setSlot = [&candidate](uint32_t slot, TrackHit const& hit) {
      candidate.slotDetId[slot] = hit.detId;
      candidate.slotClusterSize[slot] = hit.clusterSize;
      candidate.slotHitIndex[slot] = hit.index;
    };
    bool slotSet[::lst::kMaxPLSHitsInHitsSoA] = {};
    for (uint32_t i = 0; i < result.nFit; ++i) {
      const TrackHit hit = hits.hit(positions[i]);
      input.hits[i] = hit.fit;
      for (uint32_t slot = 0; slot < nSlots; ++slot)
        if (::lst::pixelSegmentHitOfSlot(slot, nSlots, nHits) == positions[i]) {
          setSlot(slot, hit);
          slotSet[slot] = true;
        }
    }
    for (uint32_t slot = 0; slot < nSlots; ++slot)
      if (!slotSet[slot])
        setSlot(slot, hits.hit(::lst::pixelSegmentHitOfSlot(slot, nSlots, nHits)));

    const uint32_t nBits = nHits < ::lst::kMaxPLSHitBitsInHitsSoA ? nHits : ::lst::kMaxPLSHitBitsInHitsSoA;
    uint8_t hitDetBits = 0;
    for (uint32_t bit = 0; bit < nBits; ++bit)
      hitDetBits |= hits.isOT(::lst::pixelSegmentHitOfSlot(bit, nBits, nHits)) << bit;

    candidate.pixelType = ::lst::PixelType::kInvalid;
    candidate.nHits = nHits;
    candidate.nSlots = nSlots;
    candidate.hitDetBits = hitDetBits;
    setUnfit(state, ::lst::encodeStateHitPixel(nHits - 1));
    return result;
  }

  // The pLS of a full state of status kOk with its closest approach pca, as LSTInputProducer computes it from a seed.
  // A failed closest approach keeps the pLS with zero closest-approach quantities and charge; the other pLS fields
  // are not set when candidate.pixelType is kInvalid.
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void makePixelSegment(FittedState const& state,
                                                       ::lst::PixelSegmentClosestApproach const& pca,
                                                       Settings const& settings,
                                                       PixelSegmentCandidate& candidate) {
    auto const& row = state.row;
    candidate.pcaStatus = pca.status;

    const float ptIn = settings.bField / std::abs(row.kappa);
    float deltaPhi = std::atan2(row.y, row.x) - row.phi;
    if (deltaPhi > std::numbers::pi_v<float>)
      deltaPhi -= 2.f * std::numbers::pi_v<float>;
    else if (deltaPhi <= -std::numbers::pi_v<float>)
      deltaPhi += 2.f * std::numbers::pi_v<float>;
    const auto pixelType = ::lst::pixelSegmentPassesPtCut(ptIn, pca.ptErr, settings.ptCut)
                               ? ::lst::pixelSegmentType(ptIn, pca.ptErr, deltaPhi, settings.ptCut)
                               : ::lst::PixelType::kInvalid;
    candidate.pixelType = pixelType;
    if (pixelType == ::lst::PixelType::kInvalid)
      return;

    ::lst::PixelSegmentKinematics& kinematics = candidate.kinematics;
    ::lst::pixelSegmentPCAPosition(
        pca.px, pca.py, pca.pz, pca.dxy, pca.dz, kinematics.pcaX, kinematics.pcaY, kinematics.pcaZ);
    kinematics.ptPCA = std::sqrt(pca.px * pca.px + pca.py * pca.py);
    kinematics.etaPCA = kinematics.ptPCA > 0.f ? std::asinh(pca.pz / kinematics.ptPCA) : 0.f;
    kinematics.phiPCA = std::atan2(pca.py, pca.px);
    kinematics.lastHitX = row.x;
    kinematics.lastHitY = row.y;
    kinematics.lastHitZ = row.z;
    kinematics.dxy = pca.dxy;
    kinematics.dz = pca.dz;
    candidate.charge = pca.charge;
    candidate.superbin = ::lst::pixelSegmentSuperbin(kinematics.etaPCA, kinematics.phiPCA, pca.dz);
    candidate.ptIn = ptIn;
    candidate.ptErr = pca.ptErr;
    candidate.px = ptIn * std::cos(row.phi);
    candidate.py = ptIn * std::sin(row.phi);
    candidate.pz = ptIn * row.cotTheta;
    candidate.etaErr = pca.etaErr;
    candidate.eta = std::asinh(row.cotTheta);
    candidate.phi = row.phi;
    candidate.deltaPhi = deltaPhi;
  }

  // The same, with the closest approach from the pixel-track state in tracks and the charge of the stored state.
  template <typename TrackView>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE void makePixelSegment(FittedState const& state,
                                                       TrackView const& tracks,
                                                       uint32_t track,
                                                       Settings const& settings,
                                                       PixelSegmentCandidate& candidate) {
    makePixelSegment(state,
                     ::lst::closestApproachFromPixelTrack(tracks, track, settings.bField, state.row.charge),
                     settings,
                     candidate);
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lstInputDevice

#endif
