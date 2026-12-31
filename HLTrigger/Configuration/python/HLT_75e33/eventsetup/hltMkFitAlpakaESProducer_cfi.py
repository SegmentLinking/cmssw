import FWCore.ParameterSet.Config as cms

# MkFitAlpaka's ES product (the mkFit geometry, material and iteration configuration on the device): with the mkFit
# seeder (phase2MkSeeder) its module planes and material are those of the seed fits (hltMkFitSeederSeedsMkFitDevice
# mkFitES), also with the host mkFit chain; with trackingMkFitAlpaka the same producer serves the device mkFit chain
# (customizeHLTforMkFitAlpaka adds it only if it is not in the process)
def _addMkFitAlpakaESProducer(process):
    if not hasattr(process, 'hltMkFitAlpakaESProducer'):
        process.hltMkFitAlpakaESProducer = cms.ESProducer("MkFitAlpakaESProducer@alpaka",
            ComponentName = cms.string('hltMkFitAlpakaES'),
            iterationConfig = cms.ESInputTag('', 'hltInitialStepTrackCandidatesMkFitConfig')
        )

from Configuration.ProcessModifiers.phase2MkSeeder_cff import phase2MkSeeder
modifyHLTForMkFitAlpakaESProducer_ = phase2MkSeeder.makeProcessModifier(_addMkFitAlpakaESProducer)
