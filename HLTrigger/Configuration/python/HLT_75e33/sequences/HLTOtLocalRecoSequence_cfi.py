import FWCore.ParameterSet.Config as cms

from ..modules.hltMeasurementTrackerEvent_cfi import *
from ..modules.hltSiPhase2RecHits_cfi import *

HLTOtLocalRecoSequence = cms.Sequence(hltMeasurementTrackerEvent
                                      +hltSiPhase2RecHits
                                      )

from Configuration.ProcessModifiers.hltPhase2LegacyTracking_cff import hltPhase2LegacyTracking
hltPhase2LegacyTracking.toReplaceWith(HLTOtLocalRecoSequence,
                                      HLTOtLocalRecoSequence.copyAndExclude([hltSiPhase2RecHits])
                                      )

# The mkFit chain in Alpaka makes its OT rechits from the clusters
from Configuration.ProcessModifiers.trackingMkFitAlpaka_cff import trackingMkFitAlpakaDeviceSeeds
trackingMkFitAlpakaDeviceSeeds.toReplaceWith(HLTOtLocalRecoSequence,
                                             HLTOtLocalRecoSequence.copyAndExclude([hltSiPhase2RecHits])
                                             )
