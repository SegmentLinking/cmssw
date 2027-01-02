import FWCore.ParameterSet.Config as cms

# The final fit of hltInitialStepTrackCandidatesMkFitFit in Alpaka
hltInitialStepTrackCandidatesMkFitFitDevice = cms.EDProducer('MkFitAlpakaFitDeviceProducer@alpaka',
    tracks = cms.InputTag('hltInitialStepTrackCandidatesMkFitDevice'),
    tracksQueue = cms.InputTag('hltInitialStepTrackCandidatesMkFitDevice', 'queue'),
    eventOfHits = cms.InputTag('hltMkFitAlpakaEventOfHits'),
    eventOfHitsQueue = cms.InputTag('hltMkFitAlpakaEventOfHits', 'queue'),
    pixelHits = cms.InputTag('hltMkFitAlpakaEventOfHits', 'pixelIndexToHit'),
    pixelClusters = cms.InputTag('hltSiPixelClusters'),
    pixelClustersSoA = cms.InputTag('hltPhase2SiPixelClustersSoA'),
    clusterSource = cms.string('auto'),
    esData = cms.ESInputTag('', 'hltMkFitAlpakaES'),
    cpeTables = cms.string('hltMkFitAlpakaFitCpe'),
    candCutSel = cms.bool(True),
    candMinNHitsCut = cms.int32(4),
    candMinPtCut = cms.double(0.85),
    candMinPtRelaxedCut = cms.double(0.8),
    candMinAbsEtaForRelaxedCut = cms.double(1.4),
    storeHitStates = cms.bool(False),
    alpaka = cms.untracked.PSet(
        backend = cms.untracked.string('')
    )
)

from Configuration.ProcessModifiers.mtd_at_hlt_cff import mtd_at_hlt
mtd_at_hlt.toModify(hltInitialStepTrackCandidatesMkFitFitDevice, storeHitStates = True)
