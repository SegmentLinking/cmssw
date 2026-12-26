import FWCore.ParameterSet.Config as cms

hltPhase2OtRecHitsSoA = cms.EDProducer('Phase2OTRecHitsAlpaka@alpaka',
  otClusters = cms.InputTag('hltSiPhase2Clusters'),
  moduleParams = cms.ESInputTag('', 'HLT'),
  mightGet = cms.optional.untracked.vstring,
  alpaka = cms.untracked.PSet(
    backend = cms.untracked.string('')
  )
)
