import FWCore.ParameterSet.Config as cms

# The event-setup products of the mkFit chain in Alpaka: the geometry with the iteration config, the per-module tables of
# the hit input and the pixel CPE tables of the final fit
def _addProcessMkFitAlpakaESProducers(process):
    process.hltMkFitAlpakaESProducer = cms.ESProducer('MkFitAlpakaESProducer@alpaka',
        ComponentName = cms.string('hltMkFitAlpakaES'),
        iterationConfig = cms.ESInputTag('', 'hltInitialStepTrackCandidatesMkFitConfig'),
        appendToDataLabel = cms.string(''),
        alpaka = cms.untracked.PSet(backend = cms.untracked.string(''))
    )
    process.hltMkFitAlpakaHitModuleTableESProducer = cms.ESProducer('MkFitAlpakaEventOfHitsModuleTableESProducer@alpaka',
        ComponentName = cms.string('hltMkFitAlpakaHitModuleTable'),
        appendToDataLabel = cms.string(''),
        alpaka = cms.untracked.PSet(backend = cms.untracked.string(''))
    )
    process.hltMkFitAlpakaOTCpeTableESProducer = cms.ESProducer('MkFitAlpakaOTCpeTableESProducer@alpaka',
        ComponentName = cms.string('hltMkFitAlpakaOTCpeTable'),
        Phase2StripCPE = cms.ESInputTag('hltESPPhase2StripCPE', 'Phase2StripCPEHLT'),
        appendToDataLabel = cms.string(''),
        alpaka = cms.untracked.PSet(backend = cms.untracked.string(''))
    )
    process.hltMkFitAlpakaFitCpeESProducer = cms.ESProducer('MkFitAlpakaFitCpeESProducer@alpaka',
        ComponentName = cms.string('hltMkFitAlpakaFitCpe'),
        cpeFastParams = cms.string('PixelCPEFastParamsPhase2'),
        appendToDataLabel = cms.string(''),
        alpaka = cms.untracked.PSet(backend = cms.untracked.string(''))
    )

from Configuration.ProcessModifiers.trackingMkFitAlpaka_cff import trackingMkFitAlpaka
modifyConfigurationForMkFitAlpakaESProducers_ = trackingMkFitAlpaka.makeProcessModifier(_addProcessMkFitAlpakaESProducers)
