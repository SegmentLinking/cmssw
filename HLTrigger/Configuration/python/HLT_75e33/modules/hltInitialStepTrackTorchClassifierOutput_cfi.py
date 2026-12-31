import FWCore.ParameterSet.Config as cms

# belongs to the model of hltInitialStepTrackTorchClassifier
_cut = 3 * [0.26]

hltInitialStepTrackTorchClassifierOutput = cms.EDProducer("TrackTorchClassifierFromSoA",
    src = cms.InputTag("hltInitialStepTracks"),
    scores = cms.InputTag("hltInitialStepTrackTorchClassifier"),
    features = cms.InputTag("hltInitialStepTrackFeatureExtractor"),
    qualityCutsPrompt = cms.vdouble(*_cut),
    dxyThreshold = cms.double(0.5),
    qualityCutsDisplaced = cms.vdouble(*_cut)
)
