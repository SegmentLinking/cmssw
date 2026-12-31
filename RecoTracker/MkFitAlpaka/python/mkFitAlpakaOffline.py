# Phase-2 offline: the mkFit chain of an LST + mkFit iteration (today highPtTripletStep of .716 / .717) on the device
# with Alpaka: device OT rechits and EventOfHits (pixel columns from the legacy pixel rechits, row = cluster key), device
# building (MkFinderV2p2) of the host mkFit seeds, device final fit, device beam-line states and the host conversion to
# reco::Track. The host seeding, the LST input / output conversion and the host mkFit seed converter stay as they are
# (the host seed path of customizeHLTforMkFitAlpaka). Applied by a process modifier of the iteration's cff under
# trackingMkFitAlpaka (RecoTracker/IterativeTracking/python/HighPtTripletStep_cff.py), so that the configuration without
# the modifier is unchanged.
#
# The device fit applies the host fit's outlier rejection (estimateCut / maxNumberOfOutliers / maxFractionOutliers) and,
# with its storeHitStates, gives the per-hit states from which the conversion fills the TrackExtras and, with
# trajectoryInEvent, the Trajectories, as the host chain.
# Deviations from the host chain (doc/DEVIATIONS.txt):
#  - The host MkFitOutputConverter of the iteration (TrackCandidates, SeedStopInfo) stays, on demand, on the host build:
#    it runs only for its readers (the tracking DQM seed monitor).
import FWCore.ParameterSet.Config as cms

MODULE_TABLE_LABEL = 'MkFitAlpakaHitModuleTable'
CPE_ES_LABEL = 'MkFitAlpakaFitCpe'
OT_CPE_TABLE_LABEL = 'MkFitAlpakaOTCpeTable'
CPE_FAST_PARAMS = 'PixelCPEFastParamsPhase2'
OT_DEVICE = 'mkFitAlpakaOTRecHits'
EOH_DEVICE = 'mkFitAlpakaEventOfHits'

# parameters of the host MkFitFitProducer the device fit honours, besides the ones it is given explicitly
_FIT_HONOURED = {'tracks', 'eventOfHits', 'mkFitPixelHits', 'pixelCPE', 'config', 'candCutSel', 'candMinPtCut',
                 'candMinNHitsCut', 'candMinPtRelaxedCut', 'candMinAbsEtaForRelaxedCut', 'mkFitSilent',
                 'limitConcurrency', 'mightGet', 'validateHitStates', 'estimateCut', 'maxNumberOfOutliers',
                 'maxFractionOutliers', 'storeHitStates'}


def _value(pset, name, default=None):
    return getattr(pset, name).value() if hasattr(pset, name) else default


def _esByComponentName(process, name, typeSubstr):
    return [es for es in process.es_producers_().values()
            if typeSubstr in es.type_() and hasattr(es, 'ComponentName') and es.ComponentName.value() == name]


def _checkBuild(build):
    bad = []
    if _value(build, 'buildingRoutine') != 'v2p2':
        bad.append('buildingRoutine=%s (supported: v2p2)' % _value(build, 'buildingRoutine'))
    if _value(build, 'backwardFitInCMSSW', False):
        bad.append('backwardFitInCMSSW=True')
    if build.clustersToSkip.getModuleLabel() != '':
        bad.append('clustersToSkip=%s (no hit mask on the device)' % build.clustersToSkip.value())
    # minGoodStripCharge: the device has no strip charge cut; the ES configuration check (SupportedConfig.cc) requires
    # that no strip layer has a charge cut (Phase-2: has_charge is false on the strip layers), so the PSet has no effect
    if bad:
        raise RuntimeError('mkFitAlpakaOffline: %s is outside the supported configuration: %s'
                           % (build.label_(), '; '.join(bad)))


def _checkFit(fit, buildConfig):
    for name in fit.parameterNames_():
        if name in _FIT_HONOURED:
            continue
        raise RuntimeError('mkFitAlpakaOffline: %s parameter %s = %r is not supported by the device fit'
                           % (fit.label_(), name, getattr(fit, name).value()))
    if fit.config.value() != buildConfig.value():
        raise RuntimeError('mkFitAlpakaOffline: %s.config = %s, the device fit uses the building\'s %s'
                           % (fit.label_(), fit.config.value(), buildConfig.value()))


def _commonDeviceInputs(process, task, esData, hostEOH, pixHits, otHits):
    """ES producers shared by the iterations and the device hits: OT rechits from the OT clusters, the EventOfHits."""
    if not hasattr(process, 'mkFitAlpakaHitModuleTableESProducer'):
        process.mkFitAlpakaHitModuleTableESProducer = cms.ESProducer(
            'MkFitAlpakaEventOfHitsModuleTableESProducer@alpaka', ComponentName=cms.string(MODULE_TABLE_LABEL))
    if not _esByComponentName(process, CPE_FAST_PARAMS, 'PixelCPEFastParams'):
        # the module constants of the device CPE tables; the pixel hit errors from the GlobalTag genError payload, as
        # PixelCPEGeneric
        process.pixelCPEFastParamsPhase2ESProducer = cms.ESProducer(
            'PixelCPEFastParamsESProducerAlpakaPhase2@alpaka', ComponentName=cms.string(CPE_FAST_PARAMS),
            LoadTemplatesFromDB=cms.bool(True), UseErrorsFromTemplates=cms.bool(True))
    if not hasattr(process, 'mkFitAlpakaFitCpeESProducer'):
        process.mkFitAlpakaFitCpeESProducer = cms.ESProducer(
            'MkFitAlpakaFitCpeESProducer@alpaka', ComponentName=cms.string(CPE_ES_LABEL),
            cpeFastParams=cms.string(CPE_FAST_PARAMS))
    if hasattr(process, EOH_DEVICE):
        return
    if hostEOH.type_() != 'MkFitEventOfHitsProducer' or _value(hostEOH, 'useStripStripQualityDB', True):
        raise RuntimeError('mkFitAlpakaOffline: %s must be a MkFitEventOfHitsProducer with useStripStripQualityDB False'
                           % hostEOH.label_())
    if pixHits.type_() != 'MkFitSiPixelHitConverter' or otHits.type_() != 'MkFitPhase2HitConverter':
        raise RuntimeError('mkFitAlpakaOffline: expected the RecoTracker/MkFit hit converters, found %s / %s'
                           % (pixHits.type_(), otHits.type_()))
    otRecHits = getattr(process, otHits.hits.getModuleLabel())
    setattr(process, OT_DEVICE, cms.EDProducer('MkFitAlpakaOTRecHitsProducer@alpaka',
                                               src=cms.InputTag(otHits.clusters.getModuleLabel()),
                                               cpeTable=cms.string(OT_CPE_TABLE_LABEL)))
    if not hasattr(process, 'mkFitAlpakaOTCpeTableESProducer'):
        # the OT CPE of the legacy OT rechits as a device table
        process.mkFitAlpakaOTCpeTableESProducer = cms.ESProducer(
            'MkFitAlpakaOTCpeTableESProducer@alpaka', ComponentName=cms.string(OT_CPE_TABLE_LABEL),
            Phase2StripCPE=otRecHits.Phase2StripCPE)
    setattr(process, EOH_DEVICE, cms.EDProducer('MkFitAlpakaEventOfHitsProducer@alpaka',
                                                usePixelQualityDB=cms.bool(_value(hostEOH, 'usePixelQualityDB', True)),
                                                esData=esData,
                                                pixelSoA=cms.InputTag(''),
                                                pixelRecHits=cms.InputTag(pixHits.hits.getModuleLabel()),
                                                pixelClusters=cms.InputTag(pixHits.clusters.getModuleLabel()),
                                                otSoA=cms.InputTag(OT_DEVICE),
                                                otClusters=cms.InputTag(otHits.clusters.getModuleLabel()),
                                                moduleTable=cms.string(MODULE_TABLE_LABEL)))
    task.add(getattr(process, OT_DEVICE), getattr(process, EOH_DEVICE))


def mkFitAlpakaStep(process, step, task):
    """The device mkFit chain of iteration 'step' with the labels <step>TrackCandidatesMkFit (host build),
    <step>TrackCandidatesMkFitFit (host fit) and <step>Tracks (MkFitOutputTrackConverter), which it replaces with
    <step>TrackCandidatesMkFitDevice, <step>TrackCandidatesMkFitFitDevice, <step>OutConvStates and a
    MkFitAlpakaOutputTrackConverter under <step>Tracks; the new modules go to 'task'."""
    build = getattr(process, step + 'TrackCandidatesMkFit')
    fit = getattr(process, step + 'TrackCandidatesMkFitFit')
    conv = getattr(process, step + 'Tracks')
    if build.type_() != 'MkFitProducer' or fit.type_() != 'MkFitFitProducer' or \
            conv.type_() != 'MkFitOutputTrackConverter':
        raise RuntimeError('mkFitAlpakaOffline: expected MkFitProducer / MkFitFitProducer / MkFitOutputTrackConverter '
                           'for %s, found %s / %s / %s' % (step, build.type_(), fit.type_(), conv.type_()))
    if conv.src.getModuleLabel() != fit.label_() or fit.tracks.getModuleLabel() != build.label_():
        raise RuntimeError('mkFitAlpakaOffline: %s does not convert the mkFit final fit of %s'
                           % (conv.label_(), build.label_()))
    _checkBuild(build)
    _checkFit(fit, build.config)
    storeHitStates = _value(fit, 'storeHitStates', False)
    trajectoryInEvent = _value(conv, 'trajectoryInEvent', False)
    if trajectoryInEvent and not storeHitStates:
        raise RuntimeError('mkFitAlpakaOffline: %s.trajectoryInEvent needs %s.storeHitStates'
                           % (conv.label_(), fit.label_()))
    if fit.pixelCPE.value() != 'PixelCPEGeneric' or len(_esByComponentName(process, 'PixelCPEGeneric',
                                                                            'PixelCPEGeneric')) != 1:
        raise RuntimeError('mkFitAlpakaOffline: %s.pixelCPE must be the PixelCPEGeneric of the device CPE'
                           % fit.label_())
    esLabel = step + 'MkFitAlpakaES'
    esData = cms.ESInputTag('', esLabel)
    if not hasattr(process, esLabel + 'Producer'):
        setattr(process, esLabel + 'Producer', cms.ESProducer('MkFitAlpakaESProducer@alpaka',
                                                              ComponentName=cms.string(esLabel),
                                                              iterationConfig=build.config))
    hostEOH = getattr(process, build.eventOfHits.getModuleLabel())
    pixHits = getattr(process, build.pixelHits.getModuleLabel())
    otHits = getattr(process, build.stripHits.getModuleLabel())
    _commonDeviceInputs(process, task, esData, hostEOH, pixHits, otHits)

    seedConv = getattr(process, build.seeds.getModuleLabel())
    if seedConv.type_() != 'MkFitSeedConverter':
        raise RuntimeError('mkFitAlpakaOffline: %s seeds from %s, expected a MkFitSeedConverter'
                           % (build.label_(), seedConv.type_()))
    buildDevice = cms.EDProducer('MkFitAlpakaBuildProducer@alpaka',
                                 seeds=build.seeds,
                                 # the TrajectorySeeds the mkFit seeds were made from (their seed states)
                                 trajectorySeeds=seedConv.seeds,
                                 # the seed cleaner and the seed-hit sorting of the iteration config, on the host
                                 iterationConfig=build.config,
                                 nPixelHits=cms.InputTag(EOH_DEVICE, 'nPixel'),
                                 eventOfHits=cms.InputTag(EOH_DEVICE),
                                 esData=esData,
                                 removeDuplicates=build.removeDuplicates,
                                 clustersToSkip=cms.InputTag(''),
                                 buildingRoutine=build.buildingRoutine,
                                 seedCleaning=build.seedCleaning,
                                 backwardFitInCMSSW=cms.bool(_value(build, 'backwardFitInCMSSW', False)),
                                 # backward-search gate and seed cleaner: the beam spot of the host EventOfHits
                                 beamSpot=hostEOH.beamSpot)
    setattr(process, step + 'TrackCandidatesMkFitDevice', buildDevice)
    fitDevice = cms.EDProducer('MkFitAlpakaFitDeviceProducer@alpaka',
                               tracks=cms.InputTag(step + 'TrackCandidatesMkFitDevice'),
                               eventOfHits=cms.InputTag(EOH_DEVICE),
                               nPixelHits=cms.InputTag(EOH_DEVICE, 'nPixel'),
                               esData=esData,
                               candCutSel=fit.candCutSel, candMinPtCut=fit.candMinPtCut,
                               candMinNHitsCut=fit.candMinNHitsCut, candMinPtRelaxedCut=fit.candMinPtRelaxedCut,
                               candMinAbsEtaForRelaxedCut=fit.candMinAbsEtaForRelaxedCut,
                               # the outlier rejection and the per-hit states of the host fit (its defaults if unset)
                               estimateCut=cms.double(_value(fit, 'estimateCut', 20.)),
                               maxNumberOfOutliers=cms.int32(_value(fit, 'maxNumberOfOutliers', 3)),
                               maxFractionOutliers=cms.double(_value(fit, 'maxFractionOutliers', 0.3)),
                               storeHitStates=cms.bool(storeHitStates),
                               cpe=cms.bool(True), cpeTables=cms.string(CPE_ES_LABEL),
                               pixelClusters=cms.InputTag(pixHits.clusters.getModuleLabel()),
                               # no pixel cluster SoA offline: CPE cluster quantities on the host
                               pixelClustersSoA=cms.InputTag(''))
    setattr(process, step + 'TrackCandidatesMkFitFitDevice', fitDevice)
    states = cms.EDProducer('MkFitAlpakaOutConvStateProducer@alpaka',
                            tracks=cms.InputTag(step + 'TrackCandidatesMkFitFitDevice'), beamSpot=conv.beamSpot)
    setattr(process, step + 'OutConvStates', states)
    task.add(buildDevice, fitDevice, states)
    # the device conversion uses the device fit's pixel CPE and the CPE of the legacy OT rechits (WithTrackAngle)
    setattr(process, step + 'Tracks', cms.EDProducer(
        'MkFitAlpakaOutputTrackConverter',
        tracks=cms.InputTag(step + 'TrackCandidatesMkFitFitDevice'),
        status=cms.InputTag(step + 'TrackCandidatesMkFitFitDevice'),
        mkFitPixelHits=conv.mkFitPixelHits, mkFitStripHits=conv.mkFitStripHits, seeds=conv.seeds,
        propagatorAlong=conv.propagatorAlong, propagatorOpposite=conv.propagatorOpposite,
        qualityMaxInvPt=conv.qualityMaxInvPt, qualityMinTheta=conv.qualityMinTheta,
        qualityMaxR=conv.qualityMaxR, qualityMaxZ=conv.qualityMaxZ,
        qualityMaxPosErr=conv.qualityMaxPosErr, qualitySignPt=conv.qualitySignPt,
        NavigationSchool=conv.NavigationSchool, measurementTrackerEvent=conv.measurementTrackerEvent,
        algorithmName=conv.algorithmName, beamSpot=conv.beamSpot,
        # the per-hit states of the device fit: TrackExtras and Trajectories as the host conversion
        hitStates=cms.InputTag(step + 'TrackCandidatesMkFitFitDevice' if storeHitStates else ''),
        trajectoryInEvent=cms.bool(trajectoryInEvent),
        pcaStates=cms.InputTag(step + 'OutConvStates')))


def customizeHighPtTripletStepForMkFitAlpaka(process):
    """highPtTripletStep (LST + mkFit, the mkFit final fit) with the device mkFit chain."""
    if hasattr(process, 'highPtTripletStepTrackCandidatesMkFitDevice'):  # applied already
        return process
    if not hasattr(process, 'highPtTripletStepTrackCandidatesMkFit') or not hasattr(process, 'HighPtTripletStepTask'):
        return process
    mkFitAlpakaStep(process, 'highPtTripletStep', process.HighPtTripletStepTask)
    return process
