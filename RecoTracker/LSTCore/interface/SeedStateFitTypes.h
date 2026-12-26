#ifndef RecoTracker_LSTCore_interface_SeedStateFitTypes_h
#define RecoTracker_LSTCore_interface_SeedStateFitTypes_h

#include <cmath>
#include <cstdint>

#include <alpaka/alpaka.hpp>

namespace lst {

  // Outcome of the Broken Line Fit and of its checks
  enum class SeedStateStatus : uint8_t {
    kOk = 0,
    // No fit was attempted or possible: no reco::Track, or hit count out of range.
    kNotFitted,
    kNonFinite,
    // sign(kappa) differs from the charge (kappa = 0 counts as a mismatch).
    kChargeMismatch,
    // A diagonal variance of the native covariance blocks is not positive.
    kNonPositiveVariance,
  };

  // One Broken Line Fit state at the outermost fitted node, for seeding. x_T is zero at the state point and not
  // stored; the covariance is block-diagonal (circle, line).
  struct BLFStateRow {
    // Corrected outermost fitted node, global CMS frame, cm: (x, y) is the point of the circle fit, z the fitted z of
    // the line fit at the same node.
    float x, y, z;
    // kappa: signed curvature, cm^-1; its sign is the charge (CMSSW transverseCurvature = -kappa).
    float phi, cotTheta, kappa;
    // Circle covariance, upper triangle of (phi, x_T, kappa), x_T being transverse to the momentum:
    // (phi-phi, phi-xT, xT-xT, phi-kappa, xT-kappa, kappa-kappa).
    float covCircle[6];
    // Line covariance, upper triangle of (cotTheta, z): (cot-cot, cot-z, z-z).
    float covLine[3];
    int8_t charge;
  };

  // A hit as it enters the fit: global position (cm) and global covariance (cm^2) in the order of the Broken Line
  // Fit's hit errors: xx, xy, yy, xz, yz, zz.
  struct FitHit {
    float x, y, z;
    float cov[6];
  };

  // A fitted state, its outcome and the hit it sits on. An unfit state has nFit = 0 and a NaN kappa.
  struct FittedState {
    ::lst::BLFStateRow row;
    uint32_t stateHit;  // the encoded hit the state sits on: lst::encodeStateHitOT or lst::encodeStateHitPixel
    uint8_t status;     // lst::SeedStateStatus
    uint8_t nFit;       // fitted hits, 0 if unfit
    // 1 if no earlier node was more than 2 cm from the last hit transversely and the first node was the reference
    uint8_t refFallback;
  };

  // The status of a fitted state (all values finite, sign(kappa) equal to the charge, positive diagonal variances),
  // shared by the device fits and the host seed building.
  ALPAKA_FN_HOST_ACC ALPAKA_FN_INLINE ::lst::SeedStateStatus checkState(::lst::BLFStateRow const& row) {
    bool finite = std::isfinite(row.x) && std::isfinite(row.y) && std::isfinite(row.z) && std::isfinite(row.phi) &&
                  std::isfinite(row.cotTheta) && std::isfinite(row.kappa);
    for (int i = 0; i < 6; ++i)
      finite = finite && std::isfinite(row.covCircle[i]);
    for (int i = 0; i < 3; ++i)
      finite = finite && std::isfinite(row.covLine[i]);
    if (!finite)
      return ::lst::SeedStateStatus::kNonFinite;
    if (!((row.kappa > 0.f && row.charge > 0) || (row.kappa < 0.f && row.charge < 0)))
      return ::lst::SeedStateStatus::kChargeMismatch;
    if (!(row.covCircle[0] > 0.f && row.covCircle[2] > 0.f && row.covCircle[5] > 0.f && row.covLine[0] > 0.f &&
          row.covLine[2] > 0.f))
      return ::lst::SeedStateStatus::kNonPositiveVariance;
    return ::lst::SeedStateStatus::kOk;
  }

}  // namespace lst

#endif
