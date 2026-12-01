import FWCore.ParameterSet.Config as cms
from HeterogeneousCore.AlpakaCore.functions import makeSerialClone

from ..modules.hltInputLST_cfi import *
from ..modules.hltInitialStepMkFitSeeds_cfi import *
from ..modules.hltInitialStepSeeds_cfi import *
from ..modules.hltInitialStepTrackCandidates_cfi import *
from ..modules.hltInitialStepTrackCandidatesMkFit_cfi import *
from ..modules.hltInitialStepTracks_cfi import *
from ..modules.hltInitialStepTrajectorySeedsLST_cfi import *
from ..modules.hltInitialStepTrajectorySeedsLSTTracks_cfi import *
from ..modules.hltLST_cfi import *
from ..sequences.HLTMkFitInputSequence_cfi import *
from .HLTInitialStepHPSelectionSequence_cfi import *

HLTInitialStepSequence = cms.Sequence(
     hltInitialStepSeeds
    +hltInputLST
    +hltLST
    +hltInitialStepTrajectorySeedsLST
    +HLTMkFitInputSequence
    +hltInitialStepMkFitSeeds
    +hltInitialStepTrackCandidatesMkFit
    +hltInitialStepTrackCandidates
    +hltInitialStepTracks
    +HLTInitialStepHPSelectionSequence
)


# Empty sequence as a placeholder to be filled when alpakaValidationHLT is active
HLTInitialStepSequenceSerialSync = cms.Sequence()

hltInitialStepSeedsSerialSync = hltInitialStepSeeds.clone(
    InputCollection = "hltPhase2PixelTracksSerialSync"
)
hltInputLSTSerialSync = makeSerialClone(hltInputLST)
hltLSTSerialSync = makeSerialClone(hltLST,
    lstInput = "hltInputLSTSerialSync"
)
hltInitialStepTrajectorySeedsLSTSerialSync = hltInitialStepTrajectorySeedsLST.clone(
    lstOutput = "hltLSTSerialSync",
    lstInput = "hltInputLSTSerialSync"
)
hltInitialStepTrajectorySeedsLSTTracksSerialSync = hltInitialStepTrajectorySeedsLSTTracks.clone(
    src = "hltInitialStepTrajectorySeedsLSTSerialSync"
)
# Sequence for CPU vs. GPU validation, to be kept in sync with nominal one:
# A copy of the nominal sequence, dropping modules not used
# and adding a module needed for CPU vs. GPU comparisons
from Configuration.ProcessModifiers.alpakaValidationHLT_cff import alpakaValidationHLT
alpakaValidationHLT.toReplaceWith(HLTInitialStepSequenceSerialSync, cms.Sequence(
     hltInitialStepSeedsSerialSync
    +hltInputLSTSerialSync
    +hltLSTSerialSync
    +hltInitialStepTrajectorySeedsLSTSerialSync
    +hltInitialStepTrajectorySeedsLSTTracksSerialSync
))

# A copy the nominal sequence, adding a module needed for CPU vs. GPU comparisons
_HLTHeterogeneousInitialStepSequence = HLTInitialStepSequence.copy()
_HLTHeterogeneousInitialStepSequence += hltInitialStepTrajectorySeedsLSTTracks
alpakaValidationHLT.toReplaceWith(HLTInitialStepSequence, _HLTHeterogeneousInitialStepSequence)


from Configuration.ProcessModifiers.hltPhase2LegacyTracking_cff import hltPhase2LegacyTracking
hltPhase2LegacyTracking.toReplaceWith(HLTInitialStepSequence,
    HLTInitialStepSequence.copyAndExclude([
        hltInputLST,
        hltLST,
        hltInitialStepTrajectorySeedsLST,
        HLTMkFitInputSequence,
        hltInitialStepMkFitSeeds,
        hltInitialStepTrackCandidatesMkFit
    ])
)


_HLTInitialStepSequenceLST = cms.Sequence(
    hltInitialStepSeeds
    +hltInputLST
    +hltLST
    +hltInitialStepTrackCandidates
    +hltInitialStepTracks
    +HLTInitialStepHPSelectionSequence
)

from Configuration.ProcessModifiers.trackingLST_cff import trackingLST
trackingLST.toReplaceWith(HLTInitialStepSequence, _HLTInitialStepSequenceLST)


from ..modules.hltInitialStepTracksT4T5TCLST_cfi import *
_HLTInitialStepSequenceNGTScouting = cms.Sequence(
    hltInitialStepSeeds
    +hltInputLST
    +hltLST
    +hltInitialStepTrackCandidates
    +hltInitialStepTracksT4T5TCLST
)

from Configuration.ProcessModifiers.ngtScouting_cff import ngtScouting
ngtScouting.toReplaceWith(HLTInitialStepSequence,_HLTInitialStepSequenceNGTScouting)


from ..modules.hltInitialStepTrackCandidatesMkFitFit_cfi import *
_HLTInitialStepSequenceMkFitFit = cms.Sequence(
    hltInitialStepSeeds
    +hltInputLST
    +hltLST
    +hltInitialStepTrajectorySeedsLST
    +HLTMkFitInputSequence
    +hltInitialStepMkFitSeeds
    +hltInitialStepTrackCandidatesMkFit
    +hltInitialStepTrackCandidatesMkFitFit
    +hltInitialStepTracks
    +HLTInitialStepHPSelectionSequence
)

# The scouting menus have no mkFit step
from Configuration.ProcessModifiers.trackingMkFitFit_cff import trackingMkFitFit
(trackingMkFitFit & ~ngtScouting).toReplaceWith(HLTInitialStepSequence, _HLTInitialStepSequenceMkFitFit)


# The mkFit hits, building and final fit in Alpaka
from ..modules.hltInitialStepTrackCandidatesMkFitDevice_cfi import *
from ..modules.hltInitialStepTrackCandidatesMkFitFitDevice_cfi import *
from ..sequences.HLTMkFitAlpakaInputSequence_cfi import *
_HLTInitialStepSequenceMkFitAlpaka = cms.Sequence(
    hltInitialStepSeeds
    +hltInputLST
    +hltLST
    +hltInitialStepTrajectorySeedsLST
    +hltInitialStepMkFitSeeds
    +HLTMkFitAlpakaInputSequence
    +hltInitialStepTrackCandidatesMkFitDevice
    +hltInitialStepTrackCandidatesMkFitFitDevice
    +hltInitialStepTracks
    +HLTInitialStepHPSelectionSequence
)

from Configuration.ProcessModifiers.trackingMkFitAlpaka_cff import trackingMkFitAlpaka
_mkFitAlpaka = trackingMkFitAlpaka & ~ngtScouting
_mkFitAlpaka.toReplaceWith(HLTInitialStepSequence, _HLTInitialStepSequenceMkFitAlpaka)

# The two sequences with the mkFit final fit also need the module for CPU vs. GPU comparisons
_HLTHeterogeneousInitialStepSequenceMkFitFit = HLTInitialStepSequence.copy()
_HLTHeterogeneousInitialStepSequenceMkFitFit += hltInitialStepTrajectorySeedsLSTTracks
(alpakaValidationHLT & ((trackingMkFitFit & ~ngtScouting) | _mkFitAlpaka)).toReplaceWith(
    HLTInitialStepSequence, _HLTHeterogeneousInitialStepSequenceMkFitFit
)

# With the input of LST and the seeds in Alpaka: no TrajectorySeeds, also not for the CPU vs. GPU comparisons
from ..modules.hltInitialStepMkFitSeedsDevice_cfi import *
from ..modules.hltInitialStepOutConvStates_cfi import *
from ..modules.hltInputLSTDevice_cfi import *
_HLTInitialStepSequenceMkFitAlpakaDeviceSeeds = cms.Sequence(
    HLTMkFitAlpakaInputSequence
    +hltInputLSTDevice
    +hltLST
    +hltInitialStepMkFitSeedsDevice
    +hltInitialStepTrackCandidatesMkFitDevice
    +hltInitialStepTrackCandidatesMkFitFitDevice
    +hltInitialStepOutConvStates
    +hltInitialStepTracks
    +HLTInitialStepHPSelectionSequence
)

from Configuration.ProcessModifiers.trackingMkFitAlpaka_cff import trackingMkFitAlpakaDeviceSeeds
trackingMkFitAlpakaDeviceSeeds.toReplaceWith(HLTInitialStepSequence, _HLTInitialStepSequenceMkFitAlpakaDeviceSeeds)

# CPU vs. GPU validation of the mkFit chain in Alpaka: its SerialSync copy, up to the tracks, always with the host
# seeds
hltInitialStepMkFitSeedsSerialSync = hltInitialStepMkFitSeeds.clone(
    seeds = "hltInitialStepTrajectorySeedsLSTSerialSync"
)
hltMkFitAlpakaOTRecHitsSerialSync = makeSerialClone(hltMkFitAlpakaOTRecHits,
    seeds = "hltInitialStepMkFitSeedsSerialSync",
    produceCAHits = False
)
hltMkFitAlpakaEventOfHitsSerialSync = makeSerialClone(hltMkFitAlpakaEventOfHits,
    otSoA = "hltMkFitAlpakaOTRecHitsSerialSync",
    otSoAQueue = "hltMkFitAlpakaOTRecHitsSerialSync:queue",
    seeds = "hltInitialStepMkFitSeedsSerialSync",
    producePixelSrcRows = False
)
hltInitialStepTrackCandidatesMkFitDeviceSerialSync = makeSerialClone(hltInitialStepTrackCandidatesMkFitDevice,
    seeds = "hltInitialStepMkFitSeedsSerialSync",
    trajectorySeeds = "hltInitialStepTrajectorySeedsLSTSerialSync",
    deviceSeeds = "",
    pixelSeedStates = "",
    pixelTrackOfSeed = "",
    statusInputs = [],
    eventOfHits = "hltMkFitAlpakaEventOfHitsSerialSync"
)
hltInitialStepTrackCandidatesMkFitFitDeviceSerialSync = makeSerialClone(hltInitialStepTrackCandidatesMkFitFitDevice,
    tracks = "hltInitialStepTrackCandidatesMkFitDeviceSerialSync",
    tracksQueue = "hltInitialStepTrackCandidatesMkFitDeviceSerialSync:queue",
    eventOfHits = "hltMkFitAlpakaEventOfHitsSerialSync",
    eventOfHitsQueue = "hltMkFitAlpakaEventOfHitsSerialSync:queue",
    pixelHits = "hltMkFitAlpakaEventOfHitsSerialSync:pixelIndexToHit"
)
hltInitialStepTracksSerialSync = hltInitialStepTracks.clone()
_mkFitAlpaka.toModify(hltInitialStepTracksSerialSync,
    tracks = "hltInitialStepTrackCandidatesMkFitFitDeviceSerialSync",
    status = ["hltInitialStepTrackCandidatesMkFitDeviceSerialSync",
              "hltInitialStepTrackCandidatesMkFitFitDeviceSerialSync"],
    mkFitPixelHits = "hltMkFitAlpakaEventOfHitsSerialSync:pixelIndexToHit",
    seeds = "hltInitialStepTrajectorySeedsLSTSerialSync",
    seedCount = "",
    pcaStates = ""
)
from Configuration.ProcessModifiers.mtd_at_hlt_cff import mtd_at_hlt
(_mkFitAlpaka & mtd_at_hlt).toModify(hltInitialStepTracksSerialSync,
    hitStates = "hltInitialStepTrackCandidatesMkFitFitDeviceSerialSync"
)
_HLTInitialStepSequenceSerialSyncMkFitAlpaka = HLTInitialStepSequenceSerialSync.copy()
_HLTInitialStepSequenceSerialSyncMkFitAlpaka += cms.Sequence(
    hltInitialStepMkFitSeedsSerialSync
    +hltMkFitAlpakaOTRecHitsSerialSync
    +hltMkFitAlpakaEventOfHitsSerialSync
    +hltMkFitAlpakaPhase2ClusterIndexToHit
    +hltInitialStepTrackCandidatesMkFitDeviceSerialSync
    +hltInitialStepTrackCandidatesMkFitFitDeviceSerialSync
    +hltInitialStepTracksSerialSync
)
(alpakaValidationHLT & _mkFitAlpaka).toReplaceWith(
    HLTInitialStepSequenceSerialSync, _HLTInitialStepSequenceSerialSyncMkFitAlpaka)

# With the seeds in Alpaka the nominal sequence makes neither the legacy OT rechits nor the host pixel seeds
from ..modules.hltSiPhase2RecHits_cfi import *
trackingMkFitAlpakaDeviceSeeds.toModify(hltInputLSTSerialSync, pixelSeeds = ["hltInitialStepSeedsSerialSync"])
(alpakaValidationHLT & trackingMkFitAlpakaDeviceSeeds).toReplaceWith(HLTInitialStepSequenceSerialSync, cms.Sequence(
    hltSiPhase2RecHits
    +HLTInitialStepSequenceSerialSync.copyAndExclude([hltInitialStepTrajectorySeedsLSTTracksSerialSync])
))
