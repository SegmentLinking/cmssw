import FWCore.ParameterSet.Config as cms


def customiseTrackTorchClassifierNtuple(process):
    """Adds the training ntuple of the final track selection of the HLT, with the tracking on every event"""
    from Validation.RecoTrack.associators_cff import hltTPClusterProducer

    process.TFileService = cms.Service("TFileService", fileName=cms.string("tracks.root"))
    process.hltTPClusterProducer = hltTPClusterProducer.clone()
    process.trackTorchClassifierNtuplizer = cms.EDAnalyzer("TrackTorchClassifierNtuplizer")
    process.trackTorchClassifierNtuple = cms.EndPath(
        process.trackTorchClassifierNtuplizer, cms.Task(process.hltTPClusterProducer)
    )
    process.trackingOnEveryEvent = cms.Path(process.HLTBeamSpotSequence + process.HLTTrackingSequence)
    process.schedule = cms.Schedule(process.trackingOnEveryEvent, process.trackTorchClassifierNtuple)
    return process
