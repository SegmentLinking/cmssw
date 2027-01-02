import FWCore.ParameterSet.Config as cms

from ..modules.hltMkFitAlpakaOTRecHits_cfi import *
from ..modules.hltMkFitAlpakaEventOfHits_cfi import *
from ..modules.hltMkFitAlpakaPhase2ClusterIndexToHit_cfi import *

HLTMkFitAlpakaInputSequence = cms.Sequence(
    hltMkFitAlpakaOTRecHits
    +hltMkFitAlpakaEventOfHits
    +hltMkFitAlpakaPhase2ClusterIndexToHit
)
