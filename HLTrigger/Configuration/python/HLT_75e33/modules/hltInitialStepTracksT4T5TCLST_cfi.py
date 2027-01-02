import FWCore.ParameterSet.Config as cms

from ..modules.hltInitialStepTracks_cfi import hltInitialStepTracks as _hltInitialStepTracks
hltInitialStepTracksT4T5TCLST = _hltInitialStepTracks.clone()

# The Alpaka mkFit version of hltInitialStepTracks, not used in the scouting menus, does not read track candidates
from Configuration.ProcessModifiers.ngtScouting_cff import ngtScouting
from Configuration.ProcessModifiers.trackingMkFitAlpaka_cff import trackingMkFitAlpaka
(ngtScouting | ~trackingMkFitAlpaka).toModify(hltInitialStepTracksT4T5TCLST,
                                              src = "hltInitialStepTrackCandidates:t4t5TCsLST")
