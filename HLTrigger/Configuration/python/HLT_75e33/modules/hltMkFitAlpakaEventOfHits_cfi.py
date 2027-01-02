import FWCore.ParameterSet.Config as cms

# The hits of mkFit in Alpaka, from the pixel rechit SoA and the OT rechits made from the OT clusters. It also makes the
# pixel MkFitClusterIndexToHit ('pixelIndexToHit').
hltMkFitAlpakaEventOfHits = cms.EDProducer('MkFitAlpakaEventOfHitsProducer@alpaka',
    esData = cms.ESInputTag('', 'hltMkFitAlpakaES'),
    moduleTable = cms.string('hltMkFitAlpakaHitModuleTable'),
    pixelSoA = cms.InputTag('hltPhase2SiPixelRecHitsSoA'),
    pixelRecHits = cms.InputTag('hltSiPixelRecHits'),
    pixelClusters = cms.InputTag('hltSiPixelClusters'),
    otSoA = cms.InputTag('hltMkFitAlpakaOTRecHits'),
    otSoAQueue = cms.InputTag('hltMkFitAlpakaOTRecHits', 'queue'),
    otClusters = cms.InputTag('hltSiPhase2Clusters'),
    seeds = cms.InputTag('hltInitialStepMkFitSeeds'),
    usePixelQualityDB = cms.bool(True),
    producePixelIndexToHit = cms.bool(True),
    producePixelSrcRows = cms.bool(False),
    alpaka = cms.untracked.PSet(
        backend = cms.untracked.string('')
    )
)

# With the seeds in Alpaka the LST input also reads these hits, before the seeds
from Configuration.ProcessModifiers.trackingMkFitAlpaka_cff import trackingMkFitAlpakaDeviceSeeds
trackingMkFitAlpakaDeviceSeeds.toModify(hltMkFitAlpakaEventOfHits,
    seeds = '',
    producePixelSrcRows = True
)
