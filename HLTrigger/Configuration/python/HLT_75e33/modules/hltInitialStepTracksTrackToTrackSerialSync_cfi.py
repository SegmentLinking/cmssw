import FWCore.ParameterSet.Config as cms

from .hltInitialStepSeedsTrackToTrackSerialSync_cfi import hltInitialStepSeedsTrackToTrackSerialSync as _hltInitialStepSeedsTrackToTrackSerialSync

hltInitialStepTracksTrackToTrackSerialSync = _hltInitialStepSeedsTrackToTrackSerialSync.clone(
    monitoredTrack = "hltInitialStepTracks",
    referenceTrack = "hltInitialStepTracksSerialSync",
    topDirName = 'HLT/HeterogeneousComparisons/initialStepTracks'
)
