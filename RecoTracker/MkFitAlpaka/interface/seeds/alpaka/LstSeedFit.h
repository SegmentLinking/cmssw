#ifndef RecoTracker_MkFitAlpaka_interface_seeds_alpaka_LstSeedFit_h
#define RecoTracker_MkFitAlpaka_interface_seeds_alpaka_LstSeedFit_h

// The device seed states: the host seed creator (SeedFromConsecutiveHitsCreator::makeSeed) emulated with mkFit's
// propagation and material, for the LST seeds with an OT hit and for the pixel seeds of the pLS.

#include <cstdint>

#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESView.h"
#include "RecoTracker/MkFitAlpaka/interface/fit/CpeGeneric.h"
#include "RecoTracker/MkFitAlpaka/interface/hits/HitSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/seeds/SeedSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/tracks/TrackSoA.h"

namespace mkfitdev::lstseeds {

  // The host seed creator: the settings of its SeedCreatorPSet and propagator (made by creatorConfig from the module
  // parameters the customise takes from the menu), the region of the seed, the nominal field of FastHelix.
  struct LstSeedFitConfig {
    float hlPtMin = 0.f;  // the region's ptMin
    float hlMinOneOverPtErr = 0.f;
    float hlMaxDPhi = 0.f;
    float originR2 = 0.f;  // (OriginTransverseErrorMultiplier x the region's origin radius)^2 (cm^2)
    float originZ2 = 0.f;  // the region's origin half-length squared (cm^2)
    float tesla0 = 0.f;    // FastHelix: 0.1 x MagneticField::nominalValue()
    // retry after a float failure (the host computes in double): capped angle (rad^2) and yT (cm^2) prior variances,
    // and the q/p prior sigma capped at (1/pT + this floor) sin(theta)
    float hlSafeAngVar = 0.01f;
    float hlSafeYTVar = 25.f;
    float hlSafeInvPtFloor = 0.01f;
    // a step is 'against the momentum' only below minus this distance (cm): the host propagator does not move between
    // hits on the same plane (AnalyticalPropagator 'already on surface')
    float hlBackwardTol = 0.01f;
  };

  // the regions of the host creators: GlobalTrackingRegion() of LSTOutputConverter, and the radius and half-length of
  // the GlobalTrackingRegion of SeedGeneratorFromProtoTracksEDProducer (cm)
  constexpr float kLstRegionPtMin = 1.f, kLstRegionOriginRadius = 0.2f, kLstRegionOriginHalfLength = 22.7f;
  constexpr float kPixRegionOriginRadius = 0.2f, kPixRegionOriginHalfLength = 0.2f;

  // charge of the seed rows the hand-off leaves without a state (T5, T4, pT3, pT5): the creator fit makes it
  constexpr int16_t kCreatorFitCharge = 0;

  // the creator settings with the host's types: SeedCreatorPSet MinOneOverPtError and OriginTransverseErrorMultiplier,
  // the propagator's MaxDPhi, MagneticField::nominalValue() (kGauss), the region's ptMin, origin radius and half-length
  inline LstSeedFitConfig creatorConfig(double minOneOverPtError,
                                        double originTransverseErrorMultiplier,
                                        double maxDPhi,
                                        int nominalField,
                                        float ptMin,
                                        float originRadius,
                                        float originHalfLength) {
    LstSeedFitConfig cfg;
    cfg.hlPtMin = ptMin;
    cfg.hlMinOneOverPtErr = minOneOverPtError;
    cfg.hlMaxDPhi = maxDPhi;
    const double transverse = originTransverseErrorMultiplier * originRadius;
    cfg.originR2 = transverse * transverse;
    cfg.originZ2 = double(originHalfLength) * double(originHalfLength);
    cfg.tesla0 = 0.1 * nominalField;
    return cfg;
  }

  // the pLS seed state: the creator of the menu's pixel seeds (SeedGeneratorFromProtoTracksEDProducer) emulated on the
  // device, then its state at the beam-line PCA (TSCBLBuilderNoMaterial, as LSTInputProducer). One row per pixel track.
  constexpr int kMaxPixSeedHits = ::mkfitdev::kMaxTrkHits;  // hits per pixel track (more: no pLS, counted)
  struct PixSeedIn {
    ::mkfitdev::HitOnTrack hot[kMaxPixSeedHits];  // (mkFit layer, hit index) in the creator's order (radius)
    int32_t nh;                                   // fewer than two hits: not fitted (status kPixNotFitted)
    float vx, vy;                                 // region origin = the proto track's vertex (FastHelix vertex)
    float ptMin;                                  // region ptMin = the proto track's pT
  };
  enum PixSeedStatus : int32_t {
    kPixNotFitted = -1,
    kPixOk = 0,
    kPixRejDPhi = 1,      // creator failure: a step turned by more than MaxDPhi
    kPixRejBackward = 2,  // creator failure: a step against the momentum
    kPixRejInvalid = 3    // creator failure: invalid propagation / update / non-finite state
  };
  struct PixSeedOut {
    int32_t status;                               // PixSeedStatus
    int32_t charge;                               // fitted charge (kPixOk)
    int32_t pcaStatus;                            // mkfitdev::pca::PcaStatus
    float par[6];                                 // KF state on the last hit, mkFit CCS (x, y, z, 1/pT, phi, theta)
    float err[21];                                // its errors (packed lower triangle, TrackSoA order)
    float pcaX, pcaY, pcaZ, pcaPx, pcaPy, pcaPz;  // TSCBL state at the PCA (GlobalPoint / GlobalVector, float)
    float ptErr, etaErr;  // LSTInputProducer: reco::TrackBase ptError / etaError formulas on the TSCBL perigee error
  };
  struct PixSeedBeam {
    float x, y, z, dxdz, dydz;  // reco::BeamSpot position and slopes (TSCBLBuilderNoMaterial's beam line)
  };

  // The pixel CPE of the creator's hit refit (TTRHBuilderWithTrackAngle: PixelCPEGeneric with the angles of the state
  // propagated to the hit): the final fit's device CPE tables and the cluster quantities per mkFit pixel row. rows =
  // nullptr: the EventOfHits pixel hits as they are.
  struct SeedFitCpe {
    ::mkfitdev::cpe::CpeTables tables{nullptr, 0, nullptr, 0, nullptr};
    const ::mkfitdev::cpe::ClusterCpe* rows = nullptr;
  };

  // the pixel seed of each seed row: row pixIdx[s] >= 0 of `states` (hltInputLSTDevice:pixelSeedStates, per pixel track
  // the device creator's seed hits and state, charge 0 = no state)
  struct PixelSeedRows {
    int32_t const* pixIdx = nullptr;
    ::mkfitdev::TrackSoAConstView states;
    int32_t nStates = 0;
  };

}  // namespace mkfitdev::lstseeds

namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::lstseeds {

  using ::mkfitdev::lstseeds::LstSeedFitConfig;

  // the device creator fit of each seed row s < n with charge kCreatorFitCharge (strip rows from nPixel in `hits`), its
  // pixel hits refitted with `cpe`; a failed seed takes its pixel seed from `pix` if it has one, else it is removed (NaN
  // error, seed_post_cleaning)
  void fitLstSeeds(Queue& queue,
                   ::mkfitdev::ESView const& es,
                   ::mkfitdev::HitSoAConstView hits,
                   uint32_t nPixel,
                   ::mkfitdev::SeedSoAView seeds,
                   int32_t n,
                   LstSeedFitConfig const& cfg,
                   ::mkfitdev::lstseeds::PixelSeedRows const& pix,
                   ::mkfitdev::lstseeds::SeedFitCpe const& cpe);

  // the creator fit of every row r < n of `in` with the region of its pixel track, then the state at the beam-line PCA
  // of the state on the last hit. Asynchronous in `queue`; `out` [n] on the device.
  void fitPixelSeeds(Queue& queue,
                     ::mkfitdev::ESView const& es,
                     ::mkfitdev::HitSoAConstView hits,
                     ::mkfitdev::lstseeds::PixSeedIn const* in,
                     ::mkfitdev::lstseeds::PixSeedOut* out,
                     int32_t n,
                     LstSeedFitConfig const& cfg,
                     ::mkfitdev::lstseeds::PixSeedBeam const& beam);

  // the beam-line part of fitPixelSeeds alone: for every row r < n of `out` with status kPixOk (par, err, charge = the
  // state on the last hit) the state at the beam-line PCA, pcaStatus, ptErr and etaErr. Asynchronous in `queue`.
  void pcaPixelSeeds(Queue& queue,
                     ::mkfitdev::lstseeds::PixSeedOut* out,
                     int32_t n,
                     ::mkfitdev::lstseeds::PixSeedBeam const& beam);

  // seed rows with a pixel track (pixIdx[s] >= 0) take its state from `states` (as LSTOutputConverter's seed =
  // *pixelSeed), except the rows the creator fit makes (kCreatorFitCharge) and pixel tracks without a state (charge 0)
  void applyPixelSeedStates(Queue& queue,
                            ::mkfitdev::SeedSoAView seeds,
                            int32_t n,
                            int32_t const* pixIdx,
                            ::mkfitdev::TrackSoAConstView states,
                            int32_t nStates);

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::lstseeds

#endif
