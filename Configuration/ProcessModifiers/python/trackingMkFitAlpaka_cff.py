import FWCore.ParameterSet.Config as cms

# This modifier runs the mkFit chain of the LST step (hits, building and final fit) with Alpaka, in the HLT initial step
# and in the offline highPtTripletStep. trackingMkFitFit does the same with the host modules.
trackingMkFitAlpaka = cms.Modifier()
