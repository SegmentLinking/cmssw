// LST's input device collection made on the device, in place of hltInputLST and the host pixel seeds: the OT hits from
// the device OT rechit SoA, the pLS from the device fit of the pixel-track hits (MkFitAlpaka fitPixelSeeds).
// Or (pixelSeeds set) from generic device pixel seeds: TrackSoA rows in the format of 'pixelSeedStates' (hits as (mkFit
// layer, cluster key) inside-out, the state on the last hit, charge 0 = no seed; seedIdx = row), e.g. of another seeder;
// the rows' states are taken as the seed creator's output (+ the beam-line PCA), the pLS rules are those of the pixel
// tracks, the pixel-track inputs are not read and 'pixelSeedStates' is a copy of the rows. Optional
// pixelSeedsPLSStates: per row another state for the pLS (e.g. at the last pixel hit of a seed ending on an OT hit).
// Pixel tracks: seedIdx = the edm pixel track index, numbered on the device as PixelTrackProducerFromSoAAlpaka numbers
// its tracks (descending pT of the converted ones; the counts from 'pixelTrackCount', MkFitAlpakaPixelTrackCountProducer),
// or (fallback, 'pixelTracks') from its SoA->edm map. The pixel SoA row -> cluster key map: the inverse of the device
// EventOfHits' 'pixelSrcRows' (the identity with its pixelRowsFromSoA), or (fallback, 'pixelRecHits') a host pass over
// the legacy pixel rechits; without the fallbacks no product of the legacy pixel chain is read.
#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <alpaka/alpaka.hpp>
#include <Eigen/Core>  // before any SoA header (Eigen columns of TracksSoA)

#include "DataFormats/BeamSpot/interface/BeamSpot.h"
#include "DataFormats/Phase2TrackerCluster/interface/Phase2TrackerCluster1D.h"
#include "DataFormats/SiPixelCluster/interface/SiPixelCluster.h"
#include "DataFormats/TrackerRecHit2D/interface/SiPixelRecHitCollection.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "DataFormats/TrackReco/interface/TrackFwd.h"
#include "DataFormats/TrackSoA/interface/alpaka/TracksSoACollection.h"
#include "DataFormats/TrackSoA/interface/TrackDefinitions.h"
#include "DataFormats/TrackSoA/interface/TracksSoA.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EDGetToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EDPutToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/ESGetToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/Event.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EventSetup.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/MakerMacros.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/stream/SynchronizingEDProducer.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "MagneticField/Engine/interface/MagneticField.h"
#include "MagneticField/Records/interface/IdealMagneticFieldRecord.h"
#include "RecoTracker/LSTCore/interface/alpaka/LSTInputDeviceCollection.h"
#include "RecoTracker/LSTCore/interface/Common.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/EventOfHitsProduct.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/StatusCollect.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/StatusProduct.h"
#include "RecoTracker/MkFitAlpaka/interface/alpaka/tracks/TrackSoADeviceCollection.h"
#include "RecoTracker/MkFitAlpaka/interface/es/ESData.h"
#include "RecoTracker/MkFitAlpaka/interface/math/TkBfield.h"
#include "RecoTracker/MkFitAlpaka/interface/othits/alpaka/OTRecHitDeviceCollection.h"
#include "RecoTracker/MkFitAlpaka/interface/othits/OTRecHitSoA.h"
#include "RecoTracker/MkFitAlpaka/interface/seeds/alpaka/LstSeedFit.h"
#include "RecoTracker/MkFitAlpaka/interface/StatusProduct.h"
#include "RecoTracker/Record/interface/TrackerRecoGeometryRecord.h"

#include "MkFitAlpakaLstInputKernels.h"
#include "MkFitAlpakaReleaseOrder.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  class MkFitAlpakaLstInputProducer : public stream::SynchronizingEDProducer<> {
    using HMS = std::vector<uint32_t>;
    using PLS = ::mkfitdev::lstin::PLS;
    static constexpr uint32_t kNoKey = ::mkfitdev::lstin::kNoKey;
    using LstInputDevice = ALPAKA_ACCELERATOR_NAMESPACE::lst::LSTInputDeviceCollection;

  public:
    explicit MkFitAlpakaLstInputProducer(edm::ParameterSet const& cfg)
        : SynchronizingEDProducer<>(cfg),
          ptCut_(cfg.getParameter<double>("ptCut")),
          seedsMode_(!cfg.getParameter<edm::InputTag>("pixelSeeds").label().empty()),
          checkIndex_(cfg.getParameter<bool>("checkPixelTrackIndex")),
          otCluToken_(consumes(cfg.getParameter<edm::InputTag>("otClusters"))),
          bsToken_(consumes(cfg.getParameter<edm::InputTag>("beamSpot"))),
          outToken_(produces()),
          creatorMinOneOverPtError_(cfg.getParameter<double>("seedCreatorMinOneOverPtError")),
          creatorOriginTransverseErrorMultiplier_(
              cfg.getParameter<double>("seedCreatorOriginTransverseErrorMultiplier")),
          propagatorMaxDPhi_(cfg.getParameter<double>("seedPropagatorMaxDPhi")) {
      otSoAToken_ = consumes(cfg.getParameter<edm::InputTag>("otSoA"));
      if (auto const q = cfg.getParameter<edm::InputTag>("otSoAQueue"); !q.label().empty())
        otSoAQueueToken_ = consumes(q);
      esDataToken_ = esConsumes(cfg.getParameter<edm::ESInputTag>("esData"));
      statesPutToken_ = produces("pixelSeedStates");
      statusPutToken_ = produces("status");
      if (seedsMode_) {
        pixelSeedsToken_ = consumes(cfg.getParameter<edm::InputTag>("pixelSeeds"));
        if (auto const& t = cfg.getParameter<edm::InputTag>("pixelSeedsPLSStates"); !t.label().empty()) {
          plsStatesToken_ = consumes(t);
          plsStates_ = true;
        }
        return;
      }
      // the pixel-track (CA) inputs; the legacy pixel rechits / clusters (pixelRecHits not empty) only for the SoA
      // row -> cluster key map when pixelSrcRows is not given or empty
      if (auto const& t = cfg.getParameter<edm::InputTag>("pixelSrcRows"); !t.label().empty())
        srcRowsToken_ = consumes(t);
      if (auto const& t = cfg.getParameter<edm::InputTag>("pixelRecHits"); !t.label().empty()) {
        pixToken_ = consumes(t);
        pixCluToken_ = consumes(cfg.getParameter<edm::InputTag>("pixelClusters"));
        pixHMSToken_ = consumes(t);
      } else if (srcRowsToken_.isUninitialized()) {
        throw cms::Exception("Configuration") << "MkFitAlpakaLstInput: neither pixelSrcRows nor pixelRecHits";
      }
      otHMSToken_ = consumes(cfg.getParameter<edm::InputTag>("otRecHitsSoA"));
      mfToken_ = esConsumes();
      eohToken_ = consumes(cfg.getParameter<edm::InputTag>("eventOfHits"));
      tracksDevToken_ = consumes(cfg.getParameter<edm::InputTag>("pixelTracksSoA"));
      if (auto const& t = cfg.getParameter<edm::InputTag>("pixelTracks"); !t.label().empty()) {
        indToEdmToken_ = consumes(t);
        recoTracksToken_ = consumes(t);
      }
      if (auto const& c = cfg.getParameter<edm::InputTag>("pixelTrackCount");
          !c.label().empty() && (indToEdmToken_.isUninitialized() || checkIndex_))
        countToken_ = consumes(c);
      if (indToEdmToken_.isUninitialized() && countToken_.isUninitialized())
        throw cms::Exception("Configuration") << "MkFitAlpakaLstInput: neither pixelTracks nor pixelTrackCount";
      if (checkIndex_ && (indToEdmToken_.isUninitialized() || countToken_.isUninitialized()))
        throw cms::Exception("Configuration")
            << "MkFitAlpakaLstInput: checkPixelTrackIndex needs pixelTracks and pixelTrackCount";
      keyStartToken_ = consumes(cfg.getParameter<edm::InputTag>("otCAKeyStart"));
    }

    static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
      edm::ParameterSetDescription desc;
      desc.add<double>("ptCut", 0.8);
      desc.add<edm::InputTag>("pixelTracks", edm::InputTag("hltPhase2PixelTracks"))
          ->setComment(
              "fallback: seedIdx = index in these edm pixel tracks (their SoA->edm map). Empty: the index is made on "
              "the device (pixelTrackCount)");
      desc.add<edm::InputTag>("pixelTrackCount", edm::InputTag(""))
          ->setComment(
              "without pixelTracks: {SoA nTracks, converted tracks} of pixelTracksSoA (the same minQuality; "
              "MkFitAlpakaPixelTrackCountProducer); seedIdx = the descending-pT rank among the converted tracks, as "
              "PixelTrackProducerFromSoAAlpaka (minNumberOfHits <= 3, minNumberOfPixelHits 0, no "
              "requireQuadsFromConsecutiveLayers)");
      desc.add<bool>("checkPixelTrackIndex", false)
          ->setComment(
              "validation: with pixelTracks and pixelTrackCount, the device index is used and compared with "
              "pixelTracks' map (LogError per event with differences)");
      desc.add<edm::InputTag>("otSoA", edm::InputTag("hltMkFitAlpakaOTRecHits"))
          ->setComment("OT hits from this device OT rechit SoA (MkFitAlpakaOTRecHitsProducer)");
      desc.add<edm::InputTag>("otSoAQueue", edm::InputTag(""))
          ->setComment(
              "early deletion of otSoA: its producer's 'queue' product; on another queue this module orders that "
              "queue after its reads of the SoA (empty = off)");
      desc.add<edm::InputTag>("eventOfHits", edm::InputTag("hltMkFitEventOfHits"))
          ->setComment("device EventOfHits (hits)");
      desc.add<edm::ESInputTag>("esData", edm::ESInputTag("", "hltMkFitAlpakaES"))
          ->setComment("MkFitAlpaka ES product");
      desc.add<edm::InputTag>("pixelRecHits", edm::InputTag("hltSiPixelRecHits"))
          ->setComment(
              "fallback: the legacy pixel rechits (and their hitsModuleStart) for the host pass when pixelSrcRows is "
              "not given or empty; empty tag: not read (pixelSrcRows exact, e.g. the identity of the EventOfHits' "
              "SoA-order rows)");
      desc.add<edm::InputTag>("otClusters", edm::InputTag("hltSiPhase2Clusters"))
          ->setComment("the clusters of the OT rechits");
      desc.add<edm::InputTag>("pixelClusters", edm::InputTag("hltSiPixelClusters"))
          ->setComment("the clusters of the pixel rechits (with pixelRecHits)");
      desc.add<edm::InputTag>("otCAKeyStart", edm::InputTag("hltMkFitAlpakaOTRecHits", "caKeyStart"))
          ->setComment(
              "the first OT cluster key per P module from the producer of otRecHitsSoA: the CA-row -> key map");
      desc.add<edm::InputTag>("pixelSrcRows", edm::InputTag(""))
          ->setComment(
              "the device EventOfHits' pixel key -> SoA row map (producePixelSrcRows), inverted here instead of the "
              "host pass over the legacy pixel rechits (empty tag or empty map: the host pass, which needs "
              "pixelRecHits)");
      desc.add<edm::InputTag>("otRecHitsSoA", edm::InputTag("hltMkFitAlpakaOTRecHits", "ca"))
          ->setComment("the module starts of the CA OT hits (the pixel and OT rechits of the pixel tracks)");
      desc.add<edm::InputTag>("pixelTracksSoA", edm::InputTag("hltPhase2PixelTrackTorchHighPuritySelector"));
      desc.add<edm::InputTag>("beamSpot", edm::InputTag("hltOnlineBeamSpot"));
      desc.add<double>("seedCreatorMinOneOverPtError", 1.0)
          ->setComment("MinOneOverPtError of the pixel seed creator the device fit emulates (hltInitialStepSeeds)");
      desc.add<double>("seedCreatorOriginTransverseErrorMultiplier", 1.0)
          ->setComment("OriginTransverseErrorMultiplier of that creator");
      desc.add<double>("seedPropagatorMaxDPhi", 1.6)->setComment("MaxDPhi of that creator's propagator");
      desc.add<edm::InputTag>("pixelSeeds", edm::InputTag(""))
          ->setComment(
              "generic device pixel seeds instead of the pixel tracks: TrackSoA rows as 'pixelSeedStates' (hits as "
              "(mkFit layer, cluster key) inside-out, the state on the last hit, charge 0 = no seed; seedIdx = row); "
              "their pLS as those of the pixel tracks from the rows' states (+ the beam-line PCA), 'pixelSeedStates' "
              "= a copy of the rows; the pixel-track inputs are then not read. Empty: the pixel tracks");
      desc.add<edm::InputTag>("pixelSeedsPLSStates", edm::InputTag(""))
          ->setComment(
              "with pixelSeeds, optional: TrackSoA rows as pixelSeeds with the state each pLS starts from instead of "
              "the seed's own (charge 0: the own), e.g. the state at the last pixel hit of a seed that ends on an "
              "outer-tracker hit (LSTInputProducer stateAtLastPixelHit); 'pixelSeedStates' keeps the seeds' states");
      descriptions.addWithDefaultLabel(desc);
    }

  private:
    // acquire: the key maps, the device fit of the pixel tracks, the pLS kernels and the counts D2H; produce (after the
    // framework's synchronisation) allocates the exact-size collection
    void acquire(device::Event const& iEvent, device::EventSetup const& iSetup) override {
      if (seedsMode_) {
        acquireSeeds(iEvent, iSetup);
        return;
      }
      auto& queue = iEvent.queue();
      auto const& otHMS = iEvent.get(otHMSToken_);
      auto const& bs = iEvent.get(bsToken_);
      auto const& otClu = iEvent.get(otCluToken_);

      // ---- host staging: OT-SoA row -> legacy OT index, pixel SoA row -> legacy cluster key (as
      //      PixelTrackProducerFromSoAAlpaka's hitmap, inverted)
      const uint32_t nOT = otClu.dataSize();
      otSoAView_ = iEvent.get(otSoAToken_).const_view();
      if (uint32_t(otSoAView_.metadata().size()) < nOT)
        throw cms::Exception("MkFitAlpakaLstInput")
            << "OT rechit SoA rows " << otSoAView_.metadata().size() << " < OT clusters " << nOT;
      const uint32_t nPixelSoA = otHMS.empty() ? 0 : otHMS[0];
      const uint32_t nOTSoA = otHMS.empty() ? 0 : otHMS.back() - nPixelSoA;
      const uint32_t nOTSoAb = std::max<uint32_t>(nOTSoA, 1);
      const uint32_t nPixb = std::max<uint32_t>(nPixelSoA, 1);
      hOtKey_.emplace(cms::alpakatools::make_host_buffer<uint32_t[]>(queue, nOTSoAb));
      hPixKey_.emplace(cms::alpakatools::make_host_buffer<uint32_t[]>(queue, nPixb));
      uint32_t* otKey = hOtKey_->data();
      uint32_t* pixKey = hPixKey_->data();
      std::fill(otKey, otKey + nOTSoAb, kNoKey);
      std::fill(pixKey, pixKey + nPixb, kNoKey);
      {
        // the producer's per-P-module first key: rows hms[i] .. hms[i+1] - 1 <-> keys keyStart[i] + j
        auto const& keyStart = iEvent.get(keyStartToken_);
        if (keyStart.size() + 1 != otHMS.size())
          throw cms::Exception("MkFitAlpakaLstInput")
              << "caKeyStart " << keyStart.size() << " != CA OT modules " << otHMS.size() - 1;
        for (uint32_t i = 0; i < keyStart.size(); ++i) {
          const uint32_t row = otHMS[i] - nPixelSoA, size = otHMS[i + 1] - otHMS[i];
          for (uint32_t j = 0; j < size && row + j < nOTSoA; ++j)
            otKey[row + j] = keyStart[i] + j;
        }
      }
      // pixel SoA row -> cluster key: the inverse of the device EventOfHits' key -> row map when it is exact (the same
      // moduleStart[det] + originalId of the same rechits and clusters; the identity with the EventOfHits' pixel rows in
      // SoA order), else the host pass over the legacy pixel rechits
      std::vector<uint32_t> const* srcRows = srcRowsToken_.isUninitialized() ? nullptr : &iEvent.get(srcRowsToken_);
      if ((srcRows && !srcRows->empty()) || pixToken_.isUninitialized()) {
        const uint32_t nKeys = srcRows ? srcRows->size() : 0;
        if (nKeys == 0 && nPixelSoA > 0)
          throw cms::Exception("MkFitAlpakaLstInput")
              << "empty pixelSrcRows for " << nPixelSoA << " pixel rechits and no pixelRecHits for the host pass";
        for (uint32_t k = 0; k < nKeys; ++k)
          if (const uint32_t soa = (*srcRows)[k]; soa < nPixelSoA)
            pixKey[soa] = k;
      } else {
        auto const& pixHits = iEvent.get(pixToken_);
        auto const& pixHMS = iEvent.get(pixHMSToken_);
        auto const& pixClu = iEvent.get(pixCluToken_);
        for (auto const& ds : pixHits) {
          if (ds.empty())
            continue;
          const uint32_t start = pixHMS[ds.begin()->det()->index()];
          for (auto const& h : ds) {
            const uint32_t k = h.firstClusterRef().index();
            const uint32_t soa = start + pixClu.data()[k].originalId();
            if (soa < nPixelSoA)
              pixKey[soa] = k;
          }
        }
      }

      auto& p = p_;
      p.ptCut = ptCut_;
      p.bsx = bs.x0();
      p.bsy = bs.y0();
      p.bsz = bs.z0();
      p.nPixelSoA = nPixelSoA;
      p.nOTSoA = nOTSoA;
      p.nOT = nOT;
      p.nPixKeys = nPixelSoA;
      p.minQuality = static_cast<int>(pixelTrack::Quality::tight);

      // ---- device copies
      dOtKey_.emplace(cms::alpakatools::make_device_buffer<uint32_t[]>(queue, nOTSoAb));
      dPixKey_.emplace(cms::alpakatools::make_device_buffer<uint32_t[]>(queue, nPixb));
      alpaka::memcpy(queue, *dOtKey_, *hOtKey_);
      alpaka::memcpy(queue, *dPixKey_, *hPixKey_);

      // ---- SoA track -> edm track index: PixelTrackProducerFromSoAAlpaka's map (fallback), or made on the device with
      //      the same numbering; the kernels stop at the map's size (the SoA's nTracks)
      const ::reco::TrackBlocksConstView tracksView = iEvent.get(tracksDevToken_).const_view();
      std::vector<uint32_t> const* i2e = indToEdmToken_.isUninitialized() ? nullptr : &iEvent.get(indToEdmToken_);
      std::vector<unsigned int> const* cnt = countToken_.isUninitialized() ? nullptr : &iEvent.get(countToken_);
      checkI2E_ = nullptr;
      if (checkIndex_) {
        // validation: the device index is used, the legacy map kept for the comparison in produce
        checkI2E_ = i2e;
        checkNTrk_ = iEvent.get(recoTracksToken_).size();
        i2e = nullptr;
      }
      if (cnt && cnt->size() != 2)
        throw cms::Exception("MkFitAlpakaLstInput") << "pixelTrackCount has " << cnt->size() << " entries, expected 2";
      const uint32_t capacity = tracksView.tracks().metadata().size();
      const uint32_t nMap = i2e ? uint32_t(i2e->size()) : std::min<uint32_t>((*cnt)[0], capacity);
      nSeedMap_ = std::max<uint32_t>(nMap, 1);
      maxTracks_ = std::min<uint32_t>(capacity, nSeedMap_);
      const uint32_t nChunks = cms::alpakatools::divide_up_by(maxTracks_, ::mkfitdev::lstin::kScanChunk);
      const uint32_t bufTracks = std::max<uint32_t>(maxTracks_, 1);
      dScratch_.emplace(cms::alpakatools::make_device_buffer<PLS[]>(queue, bufTracks));
      dPIdx_.emplace(cms::alpakatools::make_device_buffer<uint32_t[]>(queue, bufTracks));
      dHOff_.emplace(cms::alpakatools::make_device_buffer<uint32_t[]>(queue, bufTracks));
      const uint32_t nCounts = ::mkfitdev::lstin::kNCounts + 2 * nChunks;
      dCounts_.emplace(cms::alpakatools::make_device_buffer<uint32_t[]>(queue, nCounts));
      alpaka::memset(queue, *dCounts_, 0);
      dSeedOf_.emplace(cms::alpakatools::make_device_buffer<int32_t[]>(queue, nSeedMap_));
      if (i2e) {
        nStates_ = int32_t(iEvent.get(recoTracksToken_).size());
        hSeedOf_.emplace(cms::alpakatools::make_host_buffer<int32_t[]>(queue, nSeedMap_));
        for (uint32_t t = 0; t < nSeedMap_; ++t)
          hSeedOf_->data()[t] = (t < i2e->size() && (*i2e)[t] < uint32_t(nStates_)) ? int32_t((*i2e)[t]) : -1;
        alpaka::memcpy(queue, *dSeedOf_, *hSeedOf_);
      } else {
        // the same index made on the device: the descending-pT rank of the converted tracks (kCountIndexed: their
        // number)
        dIndexScratch_.emplace(cms::alpakatools::make_device_buffer<uint32_t[]>(
            queue, ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::lstin::pixelTrackIndexScratchSize(nMap)));
        ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::lstin::launchPixelTrackIndex(
            queue,
            tracksView,
            nMap,
            static_cast<int>(pixelTrack::Quality::tight),
            dSeedOf_->data(),
            dIndexScratch_->data(),
            dCounts_->data() + ::mkfitdev::lstin::kCountIndexed);
        nStates_ = int32_t((*cnt)[1]);
        if (checkIndex_) {
          hSeedOf_.emplace(cms::alpakatools::make_host_buffer<int32_t[]>(queue, nSeedMap_));
          alpaka::memcpy(queue, *hSeedOf_, *dSeedOf_);
        }
      }

      // ---- the device creator on the pixel-track hits, its state at the beam-line PCA
      auto const ev = iEvent.get(eohToken_).const_view();
      auto const& esD = iSetup.getData(esDataToken_);
      dPixIn_.emplace(cms::alpakatools::make_device_buffer<::mkfitdev::lstseeds::PixSeedIn[]>(queue, bufTracks));
      dPixOut_.emplace(cms::alpakatools::make_device_buffer<::mkfitdev::lstseeds::PixSeedOut[]>(queue, bufTracks));
      ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::lstin::launchPixSeedIn(queue,
                                                                     tracksView,
                                                                     maxTracks_,
                                                                     dPixKey_->data(),
                                                                     dOtKey_->data(),
                                                                     dSeedOf_->data(),
                                                                     p,
                                                                     ev.hits(),
                                                                     dPixIn_->data(),
                                                                     dCounts_->data());
      status_.emplace(queue);
      mkfitdev::zeroStatus(queue, *status_);
      const int nominalField = iSetup.getData(mfToken_).nominalValue();
      if (nominalField != ::mkfitdev::field::kTkBfieldNominalKGauss)
        throw cms::Exception("Configuration")
            << "MkFitAlpakaLstInput: the device field is TkBfield 3_8T, the job's field is " << nominalField
            << " kGauss";
      // the pixel seed creator; the region's ptMin is the proto track's pT, set per track
      const auto kfCfg = ::mkfitdev::lstseeds::creatorConfig(creatorMinOneOverPtError_,
                                                             creatorOriginTransverseErrorMultiplier_,
                                                             propagatorMaxDPhi_,
                                                             nominalField,
                                                             0.f,
                                                             ::mkfitdev::lstseeds::kPixRegionOriginRadius,
                                                             ::mkfitdev::lstseeds::kPixRegionOriginHalfLength);
      const ::mkfitdev::lstseeds::PixSeedBeam beam{
          float(bs.x0()), float(bs.y0()), float(bs.z0()), float(bs.dxdz()), float(bs.dydz())};
      ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::lstseeds::fitPixelSeeds(
          queue, esD.view(), ev.hits(), dPixIn_->data(), dPixOut_->data(), int32_t(maxTracks_), kfCfg, beam);

      // ---- pass 1: pLS per track + deterministic scan; counts to the host
      ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::lstin::launchPLS(queue,
                                                               tracksView,
                                                               maxTracks_,
                                                               dPixKey_->data(),
                                                               dOtKey_->data(),
                                                               otSoAView_.metadata().addressOf_detId(),
                                                               otSoAView_.metadata().addressOf_clustSize(),
                                                               dSeedOf_->data(),
                                                               p,
                                                               dScratch_->data(),
                                                               dPIdx_->data(),
                                                               dHOff_->data(),
                                                               dCounts_->data(),
                                                               dPixOut_->data());
      // the counters of the pixel seed and pLS kernels (zeroed once per event, then only added to)
      mkfitdev::StatusSources src;
      src.add(dCounts_->data() + ::mkfitdev::lstin::kCountTooManyHits, ::mkfitdev::kPixSeedTooManyHits);
      src.add(dCounts_->data() + ::mkfitdev::lstin::kCountNoRow, ::mkfitdev::kPixSeedNoRow);
      src.add(dCounts_->data() + ::mkfitdev::lstin::kCountNoLayer, ::mkfitdev::kPixSeedNoLayer);
      src.add(dCounts_->data() + ::mkfitdev::lstin::kCountBadHitCount, ::mkfitdev::kPixTrackBadHitCount);
      src.add(dCounts_->data() + ::mkfitdev::lstin::kCountNoLegacyKey, ::mkfitdev::kPixTrackNoLegacyKey);
      src.add(dCounts_->data() + ::mkfitdev::lstin::kCountNotFinite, ::mkfitdev::kPixTrackNotFinite);
      mkfitdev::collectStatus(queue, *status_, src);
      hCounts_.emplace(cms::alpakatools::make_host_buffer<uint32_t[]>(queue, ::mkfitdev::lstin::kNCounts));
      alpaka::memcpy(
          queue, *hCounts_, cms::alpakatools::make_device_view(queue, dCounts_->data(), ::mkfitdev::lstin::kNCounts));
    }

    // generic pixel seeds: the pLS from the seed rows (state on the last hit -> beam-line PCA -> pLS)
    void acquireSeeds(device::Event const& iEvent, device::EventSetup const& iSetup) {
      auto& queue = iEvent.queue();
      auto const& bs = iEvent.get(bsToken_);
      const uint32_t nOT = iEvent.get(otCluToken_).dataSize();
      otSoAView_ = iEvent.get(otSoAToken_).const_view();
      if (uint32_t(otSoAView_.metadata().size()) < nOT)
        throw cms::Exception("MkFitAlpakaLstInput")
            << "OT rechit SoA rows " << otSoAView_.metadata().size() << " < OT clusters " << nOT;
      auto const seeds = iEvent.get(pixelSeedsToken_).const_view();
      const uint32_t n = seeds.metadata().size();
      ::mkfitdev::TrackSoAConstView plsStates = seeds;
      uint32_t nPls = 0;
      if (plsStates_) {
        plsStates = iEvent.get(plsStatesToken_).const_view();
        nPls = plsStates.metadata().size();
        if (nPls != n)
          throw cms::Exception("MkFitAlpakaLstInput")
              << "pixelSeedsPLSStates rows " << nPls << " != pixelSeeds rows " << n;
      }
      p_ = ::mkfitdev::lstin::Params{};
      p_.ptCut = ptCut_;
      p_.bsx = bs.x0();
      p_.bsy = bs.y0();
      p_.bsz = bs.z0();
      p_.nOT = nOT;
      maxTracks_ = n;
      const uint32_t nChunks = cms::alpakatools::divide_up_by(maxTracks_, ::mkfitdev::lstin::kScanChunk);
      const uint32_t bufRows = std::max<uint32_t>(n, 1);
      dScratch_.emplace(cms::alpakatools::make_device_buffer<PLS[]>(queue, bufRows));
      dPIdx_.emplace(cms::alpakatools::make_device_buffer<uint32_t[]>(queue, bufRows));
      dHOff_.emplace(cms::alpakatools::make_device_buffer<uint32_t[]>(queue, bufRows));
      dCounts_.emplace(
          cms::alpakatools::make_device_buffer<uint32_t[]>(queue, ::mkfitdev::lstin::kNCounts + 2 * nChunks));
      alpaka::memset(queue, *dCounts_, 0);
      dPixOut_.emplace(cms::alpakatools::make_device_buffer<::mkfitdev::lstseeds::PixSeedOut[]>(queue, bufRows));
      status_.emplace(queue);
      mkfitdev::zeroStatus(queue, *status_);
      const ::mkfitdev::lstseeds::PixSeedBeam beam{
          float(bs.x0()), float(bs.y0()), float(bs.z0()), float(bs.dxdz()), float(bs.dydz())};
      ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::lstin::launchPLSFromSeedRows(queue,
                                                                           seeds,
                                                                           plsStates,
                                                                           nPls,
                                                                           iSetup.getData(esDataToken_).view().layers,
                                                                           n,
                                                                           otSoAView_.metadata().addressOf_detId(),
                                                                           otSoAView_.metadata().addressOf_clustSize(),
                                                                           p_,
                                                                           beam,
                                                                           dPixOut_->data(),
                                                                           dScratch_->data(),
                                                                           dPIdx_->data(),
                                                                           dHOff_->data(),
                                                                           dCounts_->data());
      mkfitdev::StatusSources src;
      src.add(dCounts_->data() + ::mkfitdev::lstin::kCountBadHitCount, ::mkfitdev::kPixTrackBadHitCount);
      src.add(dCounts_->data() + ::mkfitdev::lstin::kCountNotFinite, ::mkfitdev::kPixTrackNotFinite);
      mkfitdev::collectStatus(queue, *status_, src);
      hCounts_.emplace(cms::alpakatools::make_host_buffer<uint32_t[]>(queue, ::mkfitdev::lstin::kNCounts));
      alpaka::memcpy(
          queue, *hCounts_, cms::alpakatools::make_device_view(queue, dCounts_->data(), ::mkfitdev::lstin::kNCounts));
    }

    void produce(device::Event& iEvent, device::EventSetup const& iSetup) override {
      auto& queue = iEvent.queue();
      uint32_t const* hCounts = hCounts_->data();
      if (!seedsMode_ && checkIndex_) {
        uint32_t nDiff = 0, nT = 0;
        auto const& i2e = *checkI2E_;
        for (uint32_t t = 0; t < nSeedMap_; ++t) {
          const int32_t legacy = (t < i2e.size() && i2e[t] < checkNTrk_) ? int32_t(i2e[t]) : -1;
          nT += legacy >= 0;
          nDiff += legacy != hSeedOf_->data()[t];
        }
        nCheckEv_ += 1;
        nCheckDiffEv_ += nDiff > 0;
        nCheckDiff_ += nDiff;
        if (nDiff > 0 || nT != uint32_t(nStates_))
          edm::LogError("MkFitAlpakaLstInput") << "checkPixelTrackIndex: event " << iEvent.id().event() << ": " << nDiff
                                               << " SoA tracks with another index, legacy tracks " << nT << " ("
                                               << checkNTrk_ << "), device " << nStates_;
      }
      if (!seedsMode_ && (indToEdmToken_.isUninitialized() || checkIndex_) &&
          int32_t(hCounts[::mkfitdev::lstin::kCountIndexed]) != nStates_)
        throw cms::Exception("MkFitAlpakaLstInput")
            << "device pixel-track index: " << hCounts[::mkfitdev::lstin::kCountIndexed]
            << " tracks numbered, pixelTrackCount " << nStates_;
      const uint32_t nPLSAll = hCounts[::mkfitdev::lstin::kCountPLS];
      const uint32_t nHitsIT = hCounts[::mkfitdev::lstin::kCountHitsIT];
      const uint32_t nPLS = std::min<uint32_t>(nPLSAll, ::lst::n_max_pixel_segments_per_module);

      // ---- pass 2: the LST input collection
      LstInputDevice out(queue, int(p_.nOT + nHitsIT), int(nPLS), int(nHitsIT));
      ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::lstin::launchFillSoA(
          queue, out.view(), maxTracks_, nPLS, otSoAView_, p_, dScratch_->data(), dPIdx_->data(), dHOff_->data());
      // the last read of the OT rechit SoA: order its allocation queue after it (early deletion)
      if (!otSoAQueueToken_.isUninitialized())
        mkfitdev::orderReleaseAfterReads(queue, iEvent.get(otSoAQueueToken_));
      iEvent.emplace(outToken_, std::move(out));
      if (seedsMode_) {
        // the input seed rows as they are (the build module and the seed hand-off read them as the pixel seed states)
        auto const& in = iEvent.get(pixelSeedsToken_);
        mkfitdev::TrackSoADeviceCollection states(queue, in.const_view().metadata().size());
        alpaka::memcpy(queue, states.buffer(), in.const_buffer());
        iEvent.emplace(statesPutToken_, std::move(states));
      } else {
        // per EDM pixel track the device creator's state (charge 0 = none: failed or not tight)
        mkfitdev::TrackSoADeviceCollection states(queue, std::max(nStates_, 1));
        auto statesBuf = states.buffer();
        alpaka::memset(queue, statesBuf, 0x00);
        ALPAKA_ACCELERATOR_NAMESPACE::mkfitdev::lstin::launchPixSeedStates(
            queue, states.view(), nStates_, maxTracks_, dSeedOf_->data(), dPixOut_->data(), dPixIn_->data());
        iEvent.emplace(statesPutToken_, std::move(states));
      }
      iEvent.emplace(statusPutToken_, std::move(*status_));
      status_.reset();
      // per-event buffers: the caching allocators keep them alive until the queue has used them
      hOtKey_.reset();
      hPixKey_.reset();
      dOtKey_.reset();
      dPixKey_.reset();
      dScratch_.reset();
      dPIdx_.reset();
      dHOff_.reset();
      dCounts_.reset();
      hCounts_.reset();
      hSeedOf_.reset();
      dSeedOf_.reset();
      dIndexScratch_.reset();
      dPixIn_.reset();
      dPixOut_.reset();
    }

    void endStream() override {
      if (checkIndex_)
        edm::LogInfo("MkFitAlpakaLstInput")
            << "checkPixelTrackIndex (stream): events " << nCheckEv_ << ", with differences " << nCheckDiffEv_
            << ", SoA tracks with another index " << nCheckDiff_;
    }

    const float ptCut_;
    const bool seedsMode_;   // generic pixel seeds (pixelSeeds) instead of the pixel tracks
    const bool checkIndex_;  // validation: device pixel-track index vs the legacy map
    std::vector<uint32_t> const* checkI2E_ = nullptr;
    uint32_t checkNTrk_ = 0;
    unsigned long nCheckEv_ = 0, nCheckDiffEv_ = 0, nCheckDiff_ = 0;
    edm::EDGetTokenT<std::vector<unsigned int>> countToken_;  // device numbering (without pixelTracks)
    device::EDGetToken<mkfitdev::TrackSoADeviceCollection> pixelSeedsToken_;
    device::EDGetToken<mkfitdev::TrackSoADeviceCollection> plsStatesToken_;  // optional, with pixelSeeds
    bool plsStates_ = false;
    edm::EDGetTokenT<std::vector<uint32_t>> indToEdmToken_;
    edm::EDGetTokenT<::reco::TrackCollection> recoTracksToken_;
    device::EDGetToken<mkfitdev::OTRecHitDeviceCollection> otSoAToken_;
    edm::EDGetTokenT<unsigned long long> otSoAQueueToken_;
    ::mkfitdev::OTRecHitSoA::ConstView otSoAView_;
    edm::EDGetTokenT<SiPixelRecHitCollection> pixToken_;
    const edm::EDGetTokenT<Phase2TrackerCluster1DCollectionNew> otCluToken_;
    edm::EDGetTokenT<SiPixelClusterCollectionNew> pixCluToken_;
    edm::EDGetTokenT<HMS> pixHMSToken_;
    edm::EDGetTokenT<HMS> otHMSToken_;
    device::EDGetToken<reco::TracksSoACollection> tracksDevToken_;
    const edm::EDGetTokenT<::reco::BeamSpot> bsToken_;
    const device::EDPutToken<LstInputDevice> outToken_;

    // per-event buffers (acquire -> produce)
    template <typename T>
    using HBuf = std::optional<cms::alpakatools::host_buffer<T>>;
    template <typename T>
    using DBuf = std::optional<cms::alpakatools::device_buffer<Device, T>>;
    HBuf<uint32_t[]> hOtKey_, hPixKey_, hCounts_;
    DBuf<uint32_t[]> dOtKey_, dPixKey_, dPIdx_, dHOff_, dCounts_;
    DBuf<PLS[]> dScratch_;
    ::mkfitdev::lstin::Params p_{};
    HBuf<int32_t[]> hSeedOf_;
    DBuf<int32_t[]> dSeedOf_;
    DBuf<uint32_t[]> dIndexScratch_;
    uint32_t maxTracks_ = 0, nSeedMap_ = 1;
    int32_t nStates_ = 0;
    device::EDGetToken<mkfitdev::EventOfHitsDeviceCollection> eohToken_;
    device::EDPutToken<mkfitdev::TrackSoADeviceCollection> statesPutToken_;
    device::EDPutToken<mkfitdev::MkFitStatusDeviceObject> statusPutToken_;
    edm::EDGetTokenT<std::vector<uint32_t>> srcRowsToken_;
    edm::EDGetTokenT<std::vector<uint32_t>> keyStartToken_;
    std::optional<mkfitdev::MkFitStatusDeviceObject> status_;
    device::ESGetToken<::mkfitdev::ESData<Device>, TrackerRecoGeometryRecord> esDataToken_;
    edm::ESGetToken<MagneticField, IdealMagneticFieldRecord> mfToken_;
    const double creatorMinOneOverPtError_;
    const double creatorOriginTransverseErrorMultiplier_;
    const double propagatorMaxDPhi_;
    DBuf<::mkfitdev::lstseeds::PixSeedIn[]> dPixIn_;
    DBuf<::mkfitdev::lstseeds::PixSeedOut[]> dPixOut_;
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

DEFINE_FWK_ALPAKA_MODULE(MkFitAlpakaLstInputProducer);
