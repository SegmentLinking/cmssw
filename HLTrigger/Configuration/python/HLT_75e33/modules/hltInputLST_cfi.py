import FWCore.ParameterSet.Config as cms

hltInputLST = cms.EDProducer('LSTInputDeviceProducer@alpaka',
    ptCut = cms.double(0.8),
    pixelTracksSoA = cms.InputTag('hltPhase2PixelTrackTorchHighPuritySelector'),
    pixelTracks = cms.InputTag('hltPhase2PixelTracks'),
    pixelRecHitsSoA = cms.InputTag('hltPhase2SiPixelRecHitsSoA'),
    caOTHits = cms.InputTag('hltPhase2OtCAHitsSoA'),
    otRecHitsSoA = cms.InputTag('hltPhase2OtRecHitsSoA'),
    otModuleParams = cms.ESInputTag('', 'HLT'),
    otRecHits = cms.InputTag('hltSiPhase2RecHits'),
    beamSpot = cms.InputTag('hltOnlineBeamSpot'),
    propagator = cms.ESInputTag('', 'AnyDirectionAnalyticalPropagator'),
    alpaka = cms.untracked.PSet(
        backend = cms.untracked.string('')
    )
)

# Host LST input, built from the pixel seeds made of the pixel tracks and the legacy OT rechits; it replaces
# hltInputLST where the device input cannot run (see HLTInitialStepSequence_cfi.py).
_hltInputLSTHost = cms.EDProducer('LSTInputProducer@alpaka',
    ptCut = cms.double(0.8),
    phase2OTRecHits = cms.InputTag('hltSiPhase2RecHits'),
    beamSpot = cms.InputTag('hltOnlineBeamSpot'),
    pixelSeeds = cms.VInputTag('hltInitialStepSeeds'),
    alpaka = cms.untracked.PSet(
        backend = cms.untracked.string('')
    )
)
