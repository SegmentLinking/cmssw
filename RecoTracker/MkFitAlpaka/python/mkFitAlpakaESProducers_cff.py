import FWCore.ParameterSet.Config as cms

# The event-setup products of the offline mkFit chain in Alpaka: the geometry with the iteration config, the per-module
# tables of the hit input and the pixel CPE tables of the final fit
from RecoLocalTracker.SiPixelRecHits.pixelCPEFastParamsESProducerAlpakaPhase2_cfi import *
from RecoTracker.MkFitAlpaka.mkFitAlpakaESProducer_cfi import mkFitAlpakaESProducer as _mkFitAlpakaESProducer
from RecoTracker.MkFitAlpaka.mkFitAlpakaEventOfHitsModuleTableESProducer_cfi import mkFitAlpakaEventOfHitsModuleTableESProducer
from RecoTracker.MkFitAlpaka.mkFitAlpakaFitCpeESProducer_cfi import mkFitAlpakaFitCpeESProducer
from RecoTracker.MkFitAlpaka.mkFitAlpakaOTCpeTableESProducer_cfi import mkFitAlpakaOTCpeTableESProducer

mkFitAlpakaESProducer = _mkFitAlpakaESProducer.clone(
    ComponentName = 'mkFitAlpakaES',
    iterationConfig = ('', 'highPtTripletStepTrackCandidatesMkFitConfig'),
)
