import FWCore.ParameterSet.Config as cms

hltMkFitAlpakaPhase2ClusterIndexToHit = cms.EDProducer('MkFitAlpakaPhase2ClusterIndexToHit',
    hits = cms.InputTag('hltSiPhase2RecHits'),
    sizeFromClusters = cms.InputTag('')
)

# Without the legacy OT rechits the map has only the size: the OT hits of the tracks are made on demand
from Configuration.ProcessModifiers.trackingMkFitAlpaka_cff import trackingMkFitAlpakaDeviceSeeds
trackingMkFitAlpakaDeviceSeeds.toModify(hltMkFitAlpakaPhase2ClusterIndexToHit,
    hits = '',
    sizeFromClusters = 'hltSiPhase2Clusters'
)
