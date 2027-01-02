import FWCore.ParameterSet.Config as cms

# The building of hltInitialStepTrackCandidatesMkFit in Alpaka
hltInitialStepTrackCandidatesMkFitDevice = cms.EDProducer('MkFitAlpakaBuildProducer@alpaka',
    seeds = cms.InputTag('hltInitialStepMkFitSeeds'),
    trajectorySeeds = cms.InputTag('hltInitialStepTrajectorySeedsLST'),
    iterationConfig = cms.ESInputTag('', ''),
    deviceSeeds = cms.InputTag(''),
    pixelSeedStates = cms.InputTag(''),
    pixelTrackOfSeed = cms.InputTag(''),
    seedCreatorMinOneOverPtError = cms.double(1),
    seedCreatorOriginTransverseErrorMultiplier = cms.double(1),
    seedPropagatorMaxDPhi = cms.double(1.6),
    seedFitCpe = cms.bool(True),
    cpeTables = cms.string('hltMkFitAlpakaFitCpe'),
    pixelClusters = cms.InputTag('hltSiPixelClusters'),
    pixelClustersSoA = cms.InputTag('hltPhase2SiPixelClustersSoA'),
    statusInputs = cms.VInputTag(),
    eventOfHits = cms.InputTag('hltMkFitAlpakaEventOfHits'),
    beamSpot = cms.InputTag('hltOnlineBeamSpot'),
    esData = cms.ESInputTag('', 'hltMkFitAlpakaES'),
    seedCleaning = cms.bool(True),
    removeDuplicates = cms.bool(True),
    hotsPerSeed = cms.int32(256),
    hotsHomePerSeed = cms.int32(80),
    hotExtensionsPerSeed = cms.double(0.1),
    v2p2NodesPerSeed = cms.int32(8),
    alpaka = cms.untracked.PSet(
        backend = cms.untracked.string('')
    )
)

# The settings of the seed fit are those of the SeedCreatorPSet of hltInitialStepMkFitSeedsDevice
from Configuration.ProcessModifiers.trackingMkFitAlpaka_cff import trackingMkFitAlpakaDeviceSeeds
trackingMkFitAlpakaDeviceSeeds.toModify(hltInitialStepTrackCandidatesMkFitDevice,
    seeds = '',
    trajectorySeeds = '',
    deviceSeeds = 'hltInitialStepMkFitSeedsDevice',
    pixelSeedStates = 'hltInputLSTDevice:pixelSeedStates',
    pixelTrackOfSeed = 'hltInitialStepMkFitSeedsDevice:pixelTrackOfSeed',
    statusInputs = ['hltInputLSTDevice:status', 'hltInitialStepMkFitSeedsDevice:status']
)
