import FWCore.ParameterSet.Config as cms

hltMkFitAlpakaOTRecHits = cms.EDProducer('MkFitAlpakaOTRecHitsProducer@alpaka',
    src = cms.InputTag('hltSiPhase2Clusters'),
    cpeTable = cms.string('hltMkFitAlpakaOTCpeTable'),
    seeds = cms.InputTag('hltInitialStepMkFitSeeds'),
    alpaka = cms.untracked.PSet(
        backend = cms.untracked.string('')
    )
)
