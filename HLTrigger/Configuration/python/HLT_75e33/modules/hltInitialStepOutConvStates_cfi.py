import FWCore.ParameterSet.Config as cms

# The states of the tracks at the beam line for hltInitialStepTracks, in Alpaka
hltInitialStepOutConvStates = cms.EDProducer('MkFitAlpakaOutConvStateProducer@alpaka',
    tracks = cms.InputTag('hltInitialStepTrackCandidatesMkFitFitDevice'),
    beamSpot = cms.InputTag('hltOnlineBeamSpot'),
    alpaka = cms.untracked.PSet(
        backend = cms.untracked.string('')
    )
)
