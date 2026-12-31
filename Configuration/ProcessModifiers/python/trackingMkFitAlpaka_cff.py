import FWCore.ParameterSet.Config as cms

# This modifier runs the mkFit chain of the HLT LST initial step on the device with Alpaka (with the mkFit final fit, the default since cms-sw#52751)
trackingMkFitAlpaka = cms.Modifier()
