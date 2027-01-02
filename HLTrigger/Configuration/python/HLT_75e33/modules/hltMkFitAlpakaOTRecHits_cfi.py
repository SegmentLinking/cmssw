import FWCore.ParameterSet.Config as cms

hltMkFitAlpakaOTRecHits = cms.EDProducer('MkFitAlpakaOTRecHitsProducer@alpaka',
    src = cms.InputTag('hltSiPhase2Clusters'),
    cpeTable = cms.string('hltMkFitAlpakaOTCpeTable'),
    seeds = cms.InputTag('hltInitialStepMkFitSeeds'),
    produceCAHits = cms.bool(False),
    beamSpot = cms.InputTag('hltOnlineBeamSpot'),
    pixelRecHitSoASource = cms.InputTag('hltPhase2SiPixelRecHitsSoA'),
    alpaka = cms.untracked.PSet(
        backend = cms.untracked.string('')
    )
)

# With the seeds in Alpaka these are also the OT hits of the pixel tracks ('ca'), made before the seeds
from Configuration.ProcessModifiers.trackingMkFitAlpaka_cff import trackingMkFitAlpakaDeviceSeeds
trackingMkFitAlpakaDeviceSeeds.toModify(hltMkFitAlpakaOTRecHits,
    seeds = '',
    produceCAHits = True
)
