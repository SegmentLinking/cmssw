import FWCore.ParameterSet.Config as cms

hltMkFitAlpakaPhase2ClusterIndexToHit = cms.EDProducer('MkFitAlpakaPhase2ClusterIndexToHit',
    hits = cms.InputTag('hltSiPhase2RecHits')
)
