import FWCore.ParameterSet.Config as cms

from ..modules.hltPixelTracksSoAMonitorCPU_cfi import *
from ..modules.hltPixelTracksSoAMonitorGPU_cfi import *
from ..modules.hltPixelTracksSoACompareGPUvsCPU_cfi import *
from ..modules.hltPixelTrackToTrackSerialSync_cfi import *
from ..modules.hltInitialStepSeedsTrackToTrackSerialSync_cfi import *
from ..modules.hltInitialStepTracksTrackToTrackSerialSync_cfi import *

# Empty sequence as a placeholder to be filled when alpakaValidationHLT is active
HLTDQMTrackReconstruction = cms.Sequence()

from Configuration.ProcessModifiers.alpakaValidationHLT_cff import alpakaValidationHLT
alpakaValidationHLT.toReplaceWith(HLTDQMTrackReconstruction,
    cms.Sequence(
        hltPixelTracksSoAMonitorCPU +
        hltPixelTracksSoAMonitorGPU +
        hltPixelTracksSoACompareGPUvsCPU +
        hltPixelTrackToTrackSerialSync +
        hltInitialStepSeedsTrackToTrackSerialSync
    )
)

# The tracks of the mkFit chain in Alpaka, the scouting menus have no mkFit step
_HLTDQMTrackReconstructionMkFitAlpaka = HLTDQMTrackReconstruction.copy()
_HLTDQMTrackReconstructionMkFitAlpaka += hltInitialStepTracksTrackToTrackSerialSync

from Configuration.ProcessModifiers.trackingMkFitAlpaka_cff import trackingMkFitAlpaka
from Configuration.ProcessModifiers.ngtScouting_cff import ngtScouting
(alpakaValidationHLT & trackingMkFitAlpaka & ~ngtScouting).toReplaceWith(
    HLTDQMTrackReconstruction, _HLTDQMTrackReconstructionMkFitAlpaka)

# With the seeds in Alpaka there are no TrajectorySeeds to compare
from Configuration.ProcessModifiers.trackingMkFitAlpaka_cff import trackingMkFitAlpakaDeviceSeeds
(alpakaValidationHLT & trackingMkFitAlpakaDeviceSeeds).toReplaceWith(HLTDQMTrackReconstruction,
    HLTDQMTrackReconstruction.copyAndExclude([hltInitialStepSeedsTrackToTrackSerialSync])
)
