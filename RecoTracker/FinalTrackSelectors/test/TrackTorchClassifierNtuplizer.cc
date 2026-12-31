// Training ntuple of TrackTorchClassifierAlpaka: per track its inputs and the particle that made most of its hits
#include <algorithm>
#include <map>
#include <utility>
#include <vector>

#include "CommonTools/UtilAlgos/interface/TFileService.h"
#include "DataFormats/Portable/interface/PortableHostCollection.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "DataFormats/TrackReco/interface/TrackFwd.h"
#include "DataFormats/TrackerRecHit2D/interface/BaseTrackerRecHit.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Framework/interface/one/EDAnalyzer.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/ServiceRegistry/interface/Service.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "RecoTracker/FinalTrackSelectors/interface/TrackTorchClassifierFeaturesSoA.h"
#include "SimDataFormats/TrackingAnalysis/interface/TrackingParticle.h"
#include "SimTracker/TrackerHitAssociation/interface/ClusterTPAssociation.h"
#include "TTree.h"

class TrackTorchClassifierNtuplizer : public edm::one::EDAnalyzer<edm::one::SharedResources> {
public:
  explicit TrackTorchClassifierNtuplizer(const edm::ParameterSet& config)
      : tracksToken_(consumes(config.getParameter<edm::InputTag>("tracks"))),
        featuresToken_(consumes(config.getParameter<edm::InputTag>("features"))),
        clusterTPToken_(consumes(config.getParameter<edm::InputTag>("clusterTPMap"))) {
    usesResource(TFileService::kSharedResource);
    tree_ = edm::Service<TFileService>()->make<TTree>("tracks", "one entry per event");
    tree_->Branch("event", &event_);
    tree_->Branch("features", &features_);
    tree_->Branch("pt", &pt_);
    tree_->Branch("nHits", &nHits_);
    tree_->Branch("nMatchedHits", &nMatchedHits_);
    tree_->Branch("particlePt", &particlePt_);
    tree_->Branch("particleVxy", &particleVxy_);
    tree_->Branch("particleIsSignal", &particleIsSignal_);
  }

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
    edm::ParameterSetDescription desc;
    desc.add<edm::InputTag>("tracks", edm::InputTag("hltInitialStepTracks"));
    desc.add<edm::InputTag>("features", edm::InputTag("hltInitialStepTrackFeatureExtractor"));
    desc.add<edm::InputTag>("clusterTPMap", edm::InputTag("hltTPClusterProducer"));
    descriptions.addWithDefaultLabel(desc);
  }

private:
  void analyze(const edm::Event& event, const edm::EventSetup&) override {
    const auto& tracks = event.get(tracksToken_);
    const auto features = event.get(featuresToken_).const_view();
    const auto& clusterTPMap = event.get(clusterTPToken_);
    if (static_cast<unsigned int>(features.metadata().size()) != tracks.size())
      throw cms::Exception("Configuration")
          << "The features do not belong to the tracks: " << features.metadata().size() << " features, "
          << tracks.size() << " tracks";

    event_ = event.id().event();
    for (auto* branch : {&features_, &pt_, &particlePt_, &particleVxy_})
      branch->clear();
    for (auto* branch : {&nHits_, &nMatchedHits_, &particleIsSignal_})
      branch->clear();

    for (unsigned int i = 0; i < tracks.size(); ++i) {
      const auto f = features[i];
      for (float value : {f.dxyBeamSpot(),
                          f.dzBeamSpot(),
                          f.dxyError(),
                          f.dzError(),
                          f.normalizedChi2(),
                          f.eta(),
                          f.phi(),
                          f.etaError(),
                          f.phiError(),
                          f.ndof(),
                          f.lostInnerHits(),
                          f.lostOuterHits(),
                          f.layersWithoutMeas(),
                          f.validPixelHits(),
                          f.validStripHits()})
        features_.push_back(value);

      int nHits = 0;
      std::map<TrackingParticleRef, int> nMatched;
      for (const auto* hit : tracks[i].recHits()) {
        if (!hit->isValid())
          continue;
        ++nHits;
        const auto range = clusterTPMap.equal_range(static_cast<const BaseTrackerRecHit&>(*hit).firstClusterRef());
        for (auto match = range.first; match != range.second; ++match)
          if (match->second->eventId().bunchCrossing() == 0)
            ++nMatched[match->second];
      }
      const auto isSignal = [](const auto& match) { return match.first->eventId().event() == 0; };
      const auto best = std::max_element(nMatched.begin(), nMatched.end(), [&](const auto& a, const auto& b) {
        return std::pair(a.second, isSignal(a)) < std::pair(b.second, isSignal(b));
      });
      const bool found = best != nMatched.end();
      pt_.push_back(tracks[i].pt());
      nHits_.push_back(nHits);
      nMatchedHits_.push_back(found ? best->second : 0);
      particlePt_.push_back(found ? best->first->pt() : -1.f);
      particleVxy_.push_back(found ? best->first->vertex().rho() : -1.f);
      particleIsSignal_.push_back(found && isSignal(*best));
    }
    tree_->Fill();
  }

  const edm::EDGetTokenT<reco::TrackCollection> tracksToken_;
  const edm::EDGetTokenT<PortableHostCollection<TrackTorchClassifierFeaturesSoA>> featuresToken_;
  const edm::EDGetTokenT<ClusterTPAssociation> clusterTPToken_;
  TTree* tree_;
  unsigned long long event_;
  std::vector<float> features_, pt_, particlePt_, particleVxy_;
  std::vector<int> nHits_, nMatchedHits_, particleIsSignal_;
};

DEFINE_FWK_MODULE(TrackTorchClassifierNtuplizer);
