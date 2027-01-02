import FWCore.ParameterSet.Config as cms

# hltInitialStepTrajectorySeedsLST and hltInitialStepMkFitSeeds in Alpaka: the mkFit seeds from the LST track
# candidates, without the TrajectorySeeds
hltInitialStepMkFitSeedsDevice = cms.EDProducer('MkFitAlpakaSeedHandoff@alpaka',
    lstOutput = cms.InputTag('hltLST'),
    pixelSeedStates = cms.InputTag('hltInputLSTDevice', 'pixelSeedStates'),
    eventOfHits = cms.InputTag('hltMkFitAlpakaEventOfHits'),
    pixelTracks = cms.InputTag('hltPhase2PixelTracks'),
    otClusters = cms.InputTag('hltSiPhase2Clusters'),
    Phase2StripCPE = cms.ESInputTag('hltESPPhase2StripCPE', 'Phase2StripCPEHLT'),
    includeFourthHit = cms.bool(True),
    dropOTHitsPurePLS = cms.bool(True),
    maxITHitsToDropOTHitsPurePLS = cms.int32(3),
    maxHostRequests = cms.int32(1024),
    SeedCreatorPSet = cms.PSet(
        ComponentName = cms.string('SeedFromConsecutiveHitsCreator'),
        propagator = cms.string('PropagatorWithMaterial'),
        SeedMomentumForBOFF = cms.double(5),
        OriginTransverseErrorMultiplier = cms.double(1),
        MinOneOverPtError = cms.double(1),
        magneticField = cms.string(''),
        TTRHBuilder = cms.string('hltESPTTRHBuilderWithTrackAngle'),
        forceKinematicWithRegionDirection = cms.bool(False)
    ),
    alpaka = cms.untracked.PSet(
        backend = cms.untracked.string('')
    )
)
