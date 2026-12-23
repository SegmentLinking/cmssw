# Test of the device field (interface/math/TkBfield.h) and beam-line PCA (interface/math/PcaToBeamLine.h) against the
# host parametrised field and TSCBLBuilderNoMaterial: cmsRun fieldpca_cfg.py backend=serial_sync|cuda_async
import FWCore.ParameterSet.Config as cms
from FWCore.ParameterSet.VarParsing import VarParsing

options = VarParsing('analysis')
options.register('backend', 'serial_sync', VarParsing.multiplicity.singleton, VarParsing.varType.string,
                 'alpaka backend: serial_sync or cuda_async')
options.parseArguments()

process = cms.Process('MKFITFIELDPCATEST')
process.load('FWCore.MessageService.MessageLogger_cfi')
process.load('Configuration.StandardSequences.Accelerators_cff')
process.load('MagneticField.ParametrizedEngine.parametrizedMagneticField_OAE_3_8T_cfi')
process.source = cms.Source('EmptySource')
process.maxEvents.input = 1
process.options.accelerators = ['cpu'] if options.backend == 'serial_sync' else ['gpu-nvidia']
process.fieldPcaTest = cms.EDProducer('mkfitdev::MkFitAlpakaFieldPcaTest@alpaka',
    alpaka = cms.untracked.PSet(backend = cms.untracked.string(options.backend)))
process.p = cms.Path(process.fieldPcaTest)
