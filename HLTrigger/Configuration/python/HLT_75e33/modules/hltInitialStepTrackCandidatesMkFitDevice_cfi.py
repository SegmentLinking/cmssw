import FWCore.ParameterSet.Config as cms

# The building of hltInitialStepTrackCandidatesMkFit in Alpaka
hltInitialStepTrackCandidatesMkFitDevice = cms.EDProducer('MkFitAlpakaBuildProducer@alpaka',
    seeds = cms.InputTag('hltInitialStepMkFitSeeds'),
    trajectorySeeds = cms.InputTag('hltInitialStepTrajectorySeedsLST'),
    iterationConfig = cms.ESInputTag('', ''),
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
