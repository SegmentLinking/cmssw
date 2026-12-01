import FWCore.ParameterSet.Config as cms

# hltInputLST in Alpaka: the OT hits of mkFit, and the pixel seeds from a fit of the hits of the pixel tracks, which
# stands for hltInitialStepSeeds. The settings of the fit are those of its seed creator (seedFromProtoTracks).
hltInputLSTDevice = cms.EDProducer('MkFitAlpakaLstInputProducer@alpaka',
    ptCut = cms.double(0.8),
    otSoA = cms.InputTag('hltMkFitAlpakaOTRecHits'),
    otSoAQueue = cms.InputTag('hltMkFitAlpakaOTRecHits', 'queue'),
    otClusters = cms.InputTag('hltSiPhase2Clusters'),
    otRecHitsSoA = cms.InputTag('hltMkFitAlpakaOTRecHits', 'ca'),
    otCAKeyStart = cms.InputTag('hltMkFitAlpakaOTRecHits', 'caKeyStart'),
    pixelRecHits = cms.InputTag('hltSiPixelRecHits'),
    pixelClusters = cms.InputTag('hltSiPixelClusters'),
    pixelSrcRows = cms.InputTag('hltMkFitAlpakaEventOfHits', 'pixelSrcRows'),
    pixelTracks = cms.InputTag('hltPhase2PixelTracks'),
    pixelTracksSoA = cms.InputTag('hltPhase2PixelTrackTorchHighPuritySelector'),
    eventOfHits = cms.InputTag('hltMkFitAlpakaEventOfHits'),
    beamSpot = cms.InputTag('hltOnlineBeamSpot'),
    esData = cms.ESInputTag('', 'hltMkFitAlpakaES'),
    seedCreatorMinOneOverPtError = cms.double(1),
    seedCreatorOriginTransverseErrorMultiplier = cms.double(1),
    seedPropagatorMaxDPhi = cms.double(1.6),
    alpaka = cms.untracked.PSet(
        backend = cms.untracked.string('')
    )
)
