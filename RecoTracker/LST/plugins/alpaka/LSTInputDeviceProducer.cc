#include <Eigen/Core>  // before the SoA headers with Eigen columns

#include <cstdint>
#include <optional>
#include <vector>

#include "DataFormats/BeamSpot/interface/BeamSpot.h"
#include "DataFormats/Common/interface/Ref.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "DataFormats/TrackReco/interface/TrackFwd.h"
#include "DataFormats/TrackSoA/interface/alpaka/TracksSoACollection.h"
#include "DataFormats/TrackerRecHit2D/interface/Phase2TrackerRecHit1D.h"
#include "DataFormats/TrackingRecHitSoA/interface/alpaka/Phase2OTRecHitsSoACollection.h"
#include "DataFormats/TrackingRecHitSoA/interface/alpaka/TrackingRecHitsSoACollection.h"
#include "DataFormats/TrajectorySeed/interface/TrajectorySeedCollection.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/EDMException.h"
#include "FWCore/Utilities/interface/ESInputTag.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "Geometry/Records/interface/TrackerDigiGeometryRecord.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EDGetToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EDPutToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/ESGetToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/Event.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EventSetup.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/MakerMacros.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/stream/SynchronizingEDProducer.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "MagneticField/Engine/interface/MagneticField.h"
#include "MagneticField/Records/interface/IdealMagneticFieldRecord.h"
#include "RecoLocalTracker/Phase2TrackerRecHits/interface/alpaka/Phase2OTModuleParamsCollection.h"
#include "RecoLocalTracker/Records/interface/TkPhase2OTCPERecord.h"
#include "RecoTracker/LST/interface/BLFSeedFromState.h"
#include "RecoTracker/LST/interface/alpaka/LSTSeedFitModulesCollection.h"
#include "RecoTracker/LSTCore/interface/LSTOTHits.h"
#include "RecoTracker/LSTCore/interface/LSTPixelSeedRefs.h"
#include "RecoTracker/LSTCore/interface/alpaka/LSTInputDeviceCollection.h"
#include "TrackingTools/GeomPropagators/interface/Propagator.h"
#include "TrackingTools/Records/interface/TrackingComponentsRecord.h"

#include "LSTInputDeviceKernels.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  // LST input made on the device: the pixel tracks are fitted with the Broken Line Fit (state at the last hit) and
  // their seeds are made on the host from the states and rechits.
  class LSTInputDeviceProducer : public stream::SynchronizingEDProducer<> {
  public:
    explicit LSTInputDeviceProducer(edm::ParameterSet const& iConfig)
        : SynchronizingEDProducer<>(iConfig),
          ptCut_(iConfig.getParameter<double>("ptCut")),
          pixelTracksSoAToken_(consumes(iConfig.getParameter<edm::InputTag>("pixelTracksSoA"))),
          pixelTracksToken_(consumes(iConfig.getParameter<edm::InputTag>("pixelTracks"))),
          pixelTrackIndexToken_(consumes(iConfig.getParameter<edm::InputTag>("pixelTracks"))),
          pixelHitsToken_(consumes(iConfig.getParameter<edm::InputTag>("pixelRecHitsSoA"))),
          caModuleStartToken_(consumes(iConfig.getParameter<edm::InputTag>("caOTHits"))),
          caRecHitStartToken_(consumes(iConfig.getParameter<edm::InputTag>("otRecHitsSoA"))),
          otRecHitsSoAToken_(consumes(iConfig.getParameter<edm::InputTag>("otRecHitsSoA"))),
          otRecHitsToken_(consumes(iConfig.getParameter<edm::InputTag>("otRecHits"))),
          beamSpotToken_(consumes(iConfig.getParameter<edm::InputTag>("beamSpot"))),
          otModulesToken_(esConsumes(iConfig.getParameter<edm::ESInputTag>("otModuleParams"))),
          pixelModulesToken_(esConsumes()),
          magneticFieldToken_(esConsumes()),
          propagatorToken_(esConsumes(iConfig.getParameter<edm::ESInputTag>("propagator"))),
          lstInputPutToken_(produces()),
          lstOTHitsPutToken_(produces()),
          seedsPutToken_(produces()),
          lstPixelSeedRefsPutToken_(produces()) {}

    static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
      edm::ParameterSetDescription desc;
      desc.add<double>("ptCut", 0.8);
      desc.add<edm::InputTag>("pixelTracksSoA", edm::InputTag("hltPhase2PixelTrackTorchHighPuritySelector"));
      desc.add<edm::InputTag>("pixelTracks", edm::InputTag("hltPhase2PixelTracks"))
          ->setComment("the reco::Tracks of pixelTracksSoA and their index map, for the fitted tracks' rechits");
      desc.add<edm::InputTag>("pixelRecHitsSoA", edm::InputTag("hltPhase2SiPixelRecHitsSoA"));
      desc.add<edm::InputTag>("caOTHits", edm::InputTag("hltPhase2OtCAHitsSoA"))
          ->setComment("the CA's OT hits (Phase2OTCAHitsAlpaka): the first CA hit index of each CA OT module");
      desc.add<edm::InputTag>("otRecHitsSoA", edm::InputTag("hltPhase2OtRecHitsSoA"))
          ->setComment(
              "the OT rechits on the device (Phase2OTRecHitsAlpaka), one per OT cluster in cluster-collection order, "
              "and the OT rechit of the first cluster of each CA OT module");
      desc.add<edm::ESInputTag>("otModuleParams", edm::ESInputTag())
          ->setComment(
              "the OT module table of Phase2OTModuleParamsESProducerAlpaka, the one otRecHitsSoA was made with: the "
              "DetId, local variances and frame of each OT module, by the rechits' moduleIndex");
      desc.add<edm::InputTag>("otRecHits", edm::InputTag("hltSiPhase2RecHits"))
          ->setComment("the OT rechits of otRecHitsSoA, in the same order, for LSTOutputConverter");
      desc.add<edm::InputTag>("beamSpot", edm::InputTag("hltOnlineBeamSpot"));
      desc.add<edm::ESInputTag>("propagator", edm::ESInputTag("", "AnyDirectionAnalyticalPropagator"))
          ->setComment(
              "the any-direction analytical propagator of the seeds of the fitted pixel tracks: each state is stepped "
              "onto the surface of its last hit, or attached to it without propagation if the step fails");
      descriptions.addWithDefaultLabel(desc);
    }

    void acquire(device::Event const& iEvent, device::EventSetup const& iSetup) override {
      auto& queue = iEvent.queue();
      auto const& indexToEdm = iEvent.get(pixelTrackIndexToken_);
      const uint32_t nEdmTracks = iEvent.get(pixelTracksToken_).size();
      auto const& caModuleStart = iEvent.get(caModuleStartToken_);
      auto const& caRecHitStart = iEvent.get(caRecHitStartToken_);
      // one entry per CA OT module, as caModuleStart has one per CA OT module and one past the last
      if (caModuleStart.empty() || caRecHitStart.size() != caModuleStart.size() - 1)
        throw edm::Exception(edm::errors::EventCorruption)
            << "LSTInputDeviceProducer: " << caRecHitStart.size() << " first OT rechits of the CA OT modules for "
            << caModuleStart.size() << " CA OT module starts; the OT rechits and the CA's OT hits must be made with "
            << "the same tracker geometry";
      auto const& pixelHits = iEvent.get(pixelHitsToken_);
      auto const& beamSpot = iEvent.get(beamSpotToken_);
      nTracks_ = indexToEdm.size();
      bField_ = static_cast<float>(1. / iSetup.getData(magneticFieldToken_).inverseBzAtOriginInGeV());

      const ::lstInputDevice::Settings settings{static_cast<float>(beamSpot.x0()),
                                                static_cast<float>(beamSpot.y0()),
                                                static_cast<float>(beamSpot.z0()),
                                                ptCut_,
                                                bField_,
                                                pixelHits.nHits(),
                                                static_cast<uint32_t>(caModuleStart.size() - 1)};

      edmIndex_.emplace(cms::alpakatools::make_host_buffer<int32_t[]>(queue, nTracks_));
      for (uint32_t track = 0; track < nTracks_; ++track)
        edmIndex_->data()[track] = indexToEdm[track] < nEdmTracks ? static_cast<int32_t>(indexToEdm[track]) : -1;
      auto edmIndexDevice = cms::alpakatools::make_device_buffer<int32_t[]>(queue, nTracks_);
      alpaka::memcpy(queue, edmIndexDevice, *edmIndex_);
      auto caModuleStartDevice = cms::alpakatools::make_device_buffer<uint32_t[]>(queue, caModuleStart.size());
      alpaka::memcpy(
          queue, caModuleStartDevice, cms::alpakatools::make_host_view(caModuleStart.data(), caModuleStart.size()));
      auto caRecHitStartDevice = cms::alpakatools::make_device_buffer<uint32_t[]>(queue, caRecHitStart.size());
      alpaka::memcpy(
          queue, caRecHitStartDevice, cms::alpakatools::make_host_view(caRecHitStart.data(), caRecHitStart.size()));

      auto inputs = cms::alpakatools::make_device_buffer<::lstInputDevice::FitInput[]>(queue, nTracks_);
      auto lists = cms::alpakatools::make_device_buffer<uint32_t[]>(queue, ::lstInputDevice::kNumFitLists * nTracks_);
      auto countersDevice = cms::alpakatools::make_device_buffer<::lstInputDevice::Counters>(queue);
      alpaka::memset(queue, countersDevice, 0);
      candidates_.emplace(cms::alpakatools::make_device_buffer<PixelSegmentCandidate[]>(queue, nTracks_));
      states_.emplace(cms::alpakatools::make_device_buffer<FittedState[]>(queue, nTracks_));

      auto const pixelTracksSoA = iEvent.get(pixelTracksSoAToken_).const_view();
      lstInputDevice::prepareTracks(queue,
                                    pixelTracksSoA,
                                    nTracks_,
                                    edmIndexDevice.data(),
                                    pixelHits.const_view().trackingHits(),
                                    caModuleStartDevice.data(),
                                    caRecHitStartDevice.data(),
                                    iEvent.get(otRecHitsSoAToken_).const_view(),
                                    iSetup.getData(otModulesToken_).const_view(),
                                    iSetup.getData(pixelModulesToken_).const_view(),
                                    settings,
                                    inputs.data(),
                                    candidates_->data(),
                                    states_->data(),
                                    lists.data(),
                                    countersDevice.data());
      lstInputDevice::fitAllTracks(
          queue, nTracks_, inputs.data(), bField_, lists.data(), countersDevice.data(), states_->data());
      lstInputDevice::makePixelSegments(
          queue, pixelTracksSoA, nTracks_, settings, states_->data(), candidates_->data(), countersDevice.data());
      counters_.emplace(cms::alpakatools::make_host_buffer<::lstInputDevice::Counters>(queue));
      alpaka::memcpy(queue, *counters_, countersDevice);

      seedIndex_.emplace(cms::alpakatools::make_device_buffer<uint32_t[]>(queue, nTracks_));
      segmentIndex_.emplace(cms::alpakatools::make_device_buffer<uint32_t[]>(queue, nTracks_));
      hitOffset_.emplace(cms::alpakatools::make_device_buffer<uint32_t[]>(queue, nTracks_));
      auto totalsDevice = cms::alpakatools::make_device_buffer<::lstInputDevice::Totals>(queue);
      lstInputDevice::indexPixelSegments(queue,
                                         states_->data(),
                                         candidates_->data(),
                                         nTracks_,
                                         seedIndex_->data(),
                                         segmentIndex_->data(),
                                         hitOffset_->data(),
                                         totalsDevice.data());
      totals_.emplace(cms::alpakatools::make_host_buffer<::lstInputDevice::Totals>(queue));
      alpaka::memcpy(queue, *totals_, totalsDevice);
      statesHost_.emplace(cms::alpakatools::make_host_buffer<FittedState[]>(queue, nTracks_));
      alpaka::memcpy(queue, *statesHost_, *states_);
    }

    void produce(device::Event& iEvent, device::EventSetup const& iSetup) override {
      auto& queue = iEvent.queue();
      auto const& totals = *totals_->data();
      auto const& counters = *counters_->data();
      if (counters.nNotFitted || counters.nNonFinite || counters.nChargeMismatch || counters.nNonPositiveVariance ||
          counters.nPCANotConverged || counters.nPCANonFinite)
        edm::LogInfo("LSTInputDeviceProducer")
            << "Of " << nTracks_
            << " pixel tracks, not fitted (too few or too many hits, or no reco::Track): " << counters.nNotFitted
            << ". Fits rejected (no seed, no pLS): non-finite " << counters.nNonFinite << ", charge mismatch "
            << counters.nChargeMismatch << ", non-positive variance " << counters.nNonPositiveVariance
            << ". Closest approaches to the beam line failed (a pLS passing the pT "
            << "cut is kept, with these quantities zero): not converged " << counters.nPCANotConverged
            << ", non-finite " << counters.nPCANonFinite << ".";
      auto const& otRecHitsSoA = iEvent.get(otRecHitsSoAToken_);
      const uint32_t nOTHits = otRecHitsSoA.const_view().metadata().size();

      lst::LSTInputDeviceCollection lstInput(
          queue, nOTHits + totals.nSegmentHits, totals.nSegments, totals.nSegmentHits);
      lstInputDevice::fillLSTInput(queue,
                                   lstInput.view(),
                                   otRecHitsSoA.const_view(),
                                   iSetup.getData(otModulesToken_).const_view(),
                                   nOTHits,
                                   candidates_->data(),
                                   nTracks_,
                                   seedIndex_->data(),
                                   segmentIndex_->data(),
                                   hitOffset_->data());
      iEvent.emplace(lstInputPutToken_, std::move(lstInput));

      auto const& otRecHits = iEvent.get(otRecHitsToken_);
      std::vector<TrackingRecHit const*> otHits;
      otHits.reserve(otRecHits.dataSize());
      for (auto const& detSet : otRecHits)
        for (auto const& hit : detSet)
          otHits.push_back(&hit);
      if (otHits.size() != nOTHits)
        throw edm::Exception(edm::errors::EventCorruption)
            << "LSTInputDeviceProducer: OT rechits " << otHits.size() << " != device OT rechits " << nOTHits;
      iEvent.emplace(lstOTHitsPutToken_, lst::LSTOTHits{std::move(otHits)});

      // Seeds in seed-index order; the host applies lst::checkState like the device, as dropping a seed would shift
      // the indices of the next ones.
      auto const& pixelTracks = iEvent.get(pixelTracksToken_);
      auto const& magneticField = iSetup.getData(magneticFieldToken_);
      auto const& propagator = iSetup.getData(propagatorToken_);
      TrajectorySeedCollection seeds;
      seeds.reserve(totals.nSeeds);
      std::vector<TrackingRecHit const*> hits;
      for (uint32_t track = 0; track < nTracks_; ++track) {
        auto const& state = statesHost_->data()[track];
        if (state.status != static_cast<uint8_t>(::lst::SeedStateStatus::kOk))
          continue;
        const int32_t edmTrack = edmIndex_->data()[track];
        if (edmTrack < 0)
          throw edm::Exception(edm::errors::LogicError)
              << "LSTInputDeviceProducer: fitted pixel track " << track << " has no reco::Track";
        hits.clear();
        for (auto const& hit : pixelTracks[edmTrack].recHits())
          hits.push_back(&*hit);
        auto result = ::lst::blfSeedFromState(
            state.row, state.nFit, bField_, hits, magneticField, propagator, /*attachIfStepFails=*/true);
        if (result.status != ::lst::BLFSeedStatus::kOk &&
            result.status != ::lst::BLFSeedStatus::kAttachedAfterFailedStep)
          throw edm::Exception(edm::errors::LogicError) << "LSTInputDeviceProducer: no seed for fitted pixel track "
                                                        << track << ", status " << static_cast<int>(result.status);
        seeds.push_back(std::move(*result.seed));
      }
      if (seeds.size() != totals.nSeeds)
        throw edm::Exception(edm::errors::LogicError)
            << "LSTInputDeviceProducer: seeds " << seeds.size() << " != fitted pixel tracks " << totals.nSeeds;
      auto const seedsHandle = iEvent.emplace(seedsPutToken_, std::move(seeds));

      std::vector<edm::Ref<TrajectorySeedCollection>> seedRefs;
      seedRefs.reserve(seedsHandle->size());
      for (unsigned int iSeed = 0; iSeed < seedsHandle->size(); ++iSeed)
        seedRefs.emplace_back(seedsHandle, iSeed);
      iEvent.emplace(lstPixelSeedRefsPutToken_, lst::LSTPixelSeedRefs{std::move(seedRefs)});

      edmIndex_.reset();
      counters_.reset();
      candidates_.reset();
      states_.reset();
      statesHost_.reset();
      seedIndex_.reset();
      segmentIndex_.reset();
      hitOffset_.reset();
      totals_.reset();
    }

  private:
    using FittedState = ::lstInputDevice::FittedState;
    using PixelSegmentCandidate = ::lstInputDevice::PixelSegmentCandidate;

    const float ptCut_;
    const device::EDGetToken<reco::TracksSoACollection> pixelTracksSoAToken_;
    const edm::EDGetTokenT<::reco::TrackCollection> pixelTracksToken_;
    const edm::EDGetTokenT<std::vector<uint32_t>> pixelTrackIndexToken_;
    const device::EDGetToken<reco::TrackingRecHitsSoACollection> pixelHitsToken_;
    const edm::EDGetTokenT<std::vector<uint32_t>> caModuleStartToken_;
    const edm::EDGetTokenT<std::vector<uint32_t>> caRecHitStartToken_;
    const device::EDGetToken<reco::Phase2OTRecHitsSoACollection> otRecHitsSoAToken_;
    const edm::EDGetTokenT<Phase2TrackerRecHit1DCollectionNew> otRecHitsToken_;
    const edm::EDGetTokenT<::reco::BeamSpot> beamSpotToken_;
    const device::ESGetToken<Phase2OTModuleParamsCollection, TkPhase2OTCPERecord> otModulesToken_;
    const device::ESGetToken<lst::LSTSeedFitModulesCollection, TrackerDigiGeometryRecord> pixelModulesToken_;
    const edm::ESGetToken<MagneticField, IdealMagneticFieldRecord> magneticFieldToken_;
    const edm::ESGetToken<Propagator, TrackingComponentsRecord> propagatorToken_;
    const device::EDPutToken<lst::LSTInputDeviceCollection> lstInputPutToken_;
    const edm::EDPutTokenT<lst::LSTOTHits> lstOTHitsPutToken_;
    const edm::EDPutTokenT<TrajectorySeedCollection> seedsPutToken_;
    const edm::EDPutTokenT<lst::LSTPixelSeedRefs> lstPixelSeedRefsPutToken_;

    // passed from acquire to produce of the same event
    uint32_t nTracks_ = 0;
    float bField_ = 0.f;
    std::optional<cms::alpakatools::host_buffer<int32_t[]>> edmIndex_;
    std::optional<cms::alpakatools::host_buffer<::lstInputDevice::Counters>> counters_;
    std::optional<cms::alpakatools::device_buffer<Device, PixelSegmentCandidate[]>> candidates_;
    std::optional<cms::alpakatools::device_buffer<Device, FittedState[]>> states_;
    std::optional<cms::alpakatools::host_buffer<FittedState[]>> statesHost_;
    std::optional<cms::alpakatools::device_buffer<Device, uint32_t[]>> seedIndex_;
    std::optional<cms::alpakatools::device_buffer<Device, uint32_t[]>> segmentIndex_;
    std::optional<cms::alpakatools::device_buffer<Device, uint32_t[]>> hitOffset_;
    std::optional<cms::alpakatools::host_buffer<::lstInputDevice::Totals>> totals_;
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

DEFINE_FWK_ALPAKA_MODULE(LSTInputDeviceProducer);
