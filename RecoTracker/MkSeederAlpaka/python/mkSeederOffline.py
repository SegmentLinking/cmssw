# Phase-2 offline: the mkFit seeder (6L, alpaka) as the pixel-seed source of the LST + mkFit iteration (today
# highPtTripletStep of .716 / .717), in place of the legacy CA seeds of initialStep (quadruplets) and highPtTripletStep
# (triplets). Host-wired (stage 2a): the seeder's classified seeds become TrajectorySeeds under the label of the merged
# legacy seeds, <step>SeedsPixelsOnly, which the host LST input (lstInputProducer), the seed validation and DQM read
# unchanged; the legacy seeding modules of the two iterations and the seed-hit mask between them leave the tasks.
# The seeder reads its hits from the device EventOfHits of the all-alpaka mkFit chain (RecoTracker/MkFitAlpaka
# mkFitAlpakaOffline: pixel rows = legacy pixel cluster keys, OT rows = OT cluster keys), so it needs trackingMkFitAlpaka.
# Working point: the phase-2 HLT one (the HLT seeder JSON, the classifier v6 and its thresholds, the LST input settings
# that come with the seeder at HLT); the offline LST pT cuts stay.
# Applied by a process modifier of the iteration's cff under phase2MkSeeder & trackingMkFitAlpaka
# (RecoTracker/IterativeTracking/python/HighPtTripletStep_cff.py): the configuration without it is unchanged.
import FWCore.ParameterSet.Config as cms

# the HLT working point (HLTrigger/Configuration/python/HLT_75e33: hltMkSeederConfig, hltMkSeederForestESProducer,
# hltMkFitSeederSeedsMkFitDevice, hltMkFitSeederSeedsClassifiedDevice, hltInputLST, hltLST under phase2MkSeeder)
SEEDER_CONFIG = 'RecoTracker/MkFit/data/mkfit-phase2-seeder-6l-l6c10-effB.json'
TRIPLET_MLP = 'RecoTracker/MkFit/data/mkfit-phase2-seeder-triplet-mlp.json'
FOREST = 'RecoTracker/MkFit/data/mkfit-phase2-seed-classifier-6l-v6-n100.json'
CLASSIFIER = dict(zFold=True, threshold=0.2, thresholdAbsEtaEdges=[1.7, 2.4, 3.2],
                  thresholdsVsAbsEta=[0.43, 0.445, 0.525, 0.6575], thresholdTriplets=0.0675)
LST_INPUT = dict(stateAtLastPixelHit=True, stateAtLastPixelHitMaxPt=2.0)
LST = dict(plsT5SharedHit=True)
CONFIG_LABEL = 'mkSeederConfig'

# legacy seeding of the iterations whose seeds the seeder replaces (initialStep quadruplets, highPtTriplet triplets with
# the initialStep seed-hit mask)
_LEGACY_SEEDING = {
    'InitialStepTask': ('initialStepSeedLayers', 'initialStepTrackingRegions', 'initialStepHitDoublets',
                        'initialStepHitQuadruplets', 'initialStepSeeds'),
    'HighPtTripletStepTask': ('highPtTripletStepClusters', 'highPtTripletStepSeedLayers',
                              'highPtTripletStepTrackingRegions', 'highPtTripletStepHitDoublets',
                              'highPtTripletStepHitTriplets', 'highPtTripletStepSeeds'),
}


def mkSeederStep(process, step, task, eventOfHits, mkFitES, configFile=SEEDER_CONFIG, forestFile=FOREST,
                 classifier=CLASSIFIER, pixelHits='mkFitSiPixelHits', stripHits='mkFitSiPhase2Hits',
                 pixelClusters='siPixelClusters', otClusters='siPhase2Clusters', beamSpot='offlineBeamSpot'):
    """The seeder (<step>MkSeederSeeds), its classifier (<step>MkSeederSeedsClassified) and the TrajectorySeeds of the
    selected seeds (<step>SeedsPixelsOnly) of iteration 'step', from the device EventOfHits 'eventOfHits'; the ES
    producers are shared by the iterations with the same configuration."""
    if not hasattr(process, 'mkSeederConfigESProducer'):
        process.mkSeederConfigESProducer = cms.ESProducer('MkSeederConfigESProducer',
                                                          ComponentName=cms.string(CONFIG_LABEL),
                                                          config=cms.FileInPath(configFile))
        process.mkSeederESProducer = cms.ESProducer('MkSeederESProducer@alpaka',
                                                    config=cms.ESInputTag('', CONFIG_LABEL),
                                                    tripletMlpWeights=cms.FileInPath(TRIPLET_MLP))
        process.mkSeederForestESProducer = cms.ESProducer('MkSeederForestESProducer@alpaka',
                                                          model=cms.FileInPath(forestFile))
    seeds = cms.EDProducer('MkSeederProducer@alpaka',
                           # the hits of the device EventOfHits (rows = legacy cluster keys: pixelSoA empty, the
                           # pixel cluster charges and sizes from the legacy clusters)
                           eventOfHits=cms.InputTag(eventOfHits),
                           pixelSoA=cms.InputTag(''),
                           pixelHits=cms.InputTag(''),
                           stripHits=cms.InputTag(''),
                           pixelClusters=cms.InputTag(pixelClusters),
                           otClusters=cms.InputTag(otClusters),
                           beamSpot=cms.InputTag(beamSpot),
                           config=cms.ESInputTag('', CONFIG_LABEL),
                           tables=cms.ESInputTag('', ''),
                           mkFitES=cms.ESInputTag('', mkFitES),
                           minCandidates=cms.uint32(1572864),
                           minQuads=cms.uint32(262144))
    setattr(process, step + 'MkSeederSeeds', seeds)
    classified = cms.EDProducer('MkSeederSeedClassifier@alpaka',
                                seeds=cms.InputTag(step + 'MkSeederSeeds'),
                                forest=cms.ESInputTag('', ''),
                                zFold=cms.bool(classifier['zFold']),
                                threshold=cms.double(classifier['threshold']),
                                thresholdAbsEtaEdges=cms.vdouble(classifier['thresholdAbsEtaEdges']),
                                thresholdsVsAbsEta=cms.vdouble(classifier['thresholdsVsAbsEta']),
                                thresholdTriplets=cms.double(classifier['thresholdTriplets']))
    setattr(process, step + 'MkSeederSeedsClassified', classified)
    converter = cms.EDProducer('MkSeederTrajectorySeedConverter',
                               seeds=cms.InputTag(step + 'MkSeederSeeds'),
                               scores=cms.InputTag(step + 'MkSeederSeedsClassified'),
                               mkFitPixelHits=cms.InputTag(pixelHits),
                               mkFitStripHits=cms.InputTag(stripHits),
                               # as at HLT: without material (the seeder's states are on the last hit's module plane)
                               propagatorAlong=cms.ESInputTag('', 'AnalyticalPropagator'),
                               propagatorOpposite=cms.ESInputTag('', 'AnalyticalPropagatorOpposite'),
                               propagateToSurface=cms.bool(False))
    setattr(process, step + 'SeedsPixelsOnly', converter)
    task.add(seeds, classified, converter)
    return converter


def _labels(vtag):
    return [t.split(':')[0] if isinstance(t, str) else t.getModuleLabel() for t in vtag]


def customizeHighPtTripletStepForMkSeeder(process):
    """highPtTripletStep (LST + mkFit, the all-alpaka mkFit chain) with the mkFit seeder's seeds as the LST pixel seeds,
    in place of the merged legacy initialStep + highPtTripletStep seeds."""
    if hasattr(process, 'highPtTripletStepMkSeederSeeds'):  # applied already
        return process
    if not hasattr(process, 'HighPtTripletStepTask') or not hasattr(process, 'highPtTripletStepSeedsPixelsOnly'):
        return process
    from RecoTracker.MkFitAlpaka.mkFitAlpakaOffline import customizeHighPtTripletStepForMkFitAlpaka, EOH_DEVICE
    customizeHighPtTripletStepForMkFitAlpaka(process)
    if not hasattr(process, EOH_DEVICE):
        raise RuntimeError('mkSeederOffline: the device EventOfHits %s of the all-alpaka mkFit chain is missing' % EOH_DEVICE)
    old = process.highPtTripletStepSeedsPixelsOnly
    if old.type_() != 'SeedCombiner' or _labels(old.seedCollections) != \
            ['initialStepSeeds', 'highPtTripletStepSeeds']:
        raise RuntimeError('mkSeederOffline: highPtTripletStepSeedsPixelsOnly is not the merged legacy seeds')
    if _labels(process.lstInputProducer.pixelSeeds) != ['initialStepSeeds', 'highPtTripletStepSeeds']:
        raise RuntimeError('mkSeederOffline: lstInputProducer does not read the legacy seeds')
    for taskName, labels in _LEGACY_SEEDING.items():
        if not hasattr(process, taskName):
            raise RuntimeError('mkSeederOffline: %s is not in the process' % taskName)
        task = getattr(process, taskName)
        for label in labels:
            task.remove(getattr(process, label))
    task = process.HighPtTripletStepTask
    task.remove(old)
    mkSeederStep(process, 'highPtTripletStep', task, eventOfHits=EOH_DEVICE,
                 mkFitES=process.highPtTripletStepMkFitAlpakaESProducer.ComponentName.value())
    process.lstInputProducer.pixelSeeds = ['highPtTripletStepSeedsPixelsOnly']
    for k, v in LST_INPUT.items():
        setattr(process.lstInputProducer, k, v)
    for k, v in LST.items():
        setattr(process.lstProducer, k, v)
    _rewireFullRecoSeedConsumers(process)
    return process


# full reconstruction (RECO, not in reconstruction_trackingOnly): the phase-2 electron seeding reads the legacy LST-input
# seeds of the two iterations, (1) as the initial seeds of the ECAL-driven electron seeds (ElectronSeedProducer
# initialSeedsVector, and newCombinedSeeds) and (2) in the seed-hit masks of the tripletElectron seeds (SeedClusterRemoverPhase2
# chain initialStepSeedClusterMask (old mask highPtTripletStepClusters) -> highPtTripletStepSeedClusterMask ->
# pixelPairStepSeedClusterMask). With the seeder, a copy of its seeds with their pixel hits, one per layer (<step>SeedsForElectrons,
# like the legacy triplet / quadruplet seeds: the electron hit-pair matching assumes the two hits on different layers; the
# ElectronSeed hit mask has 8 bits) takes the place of both: one mask from
# them (no older mask: highPtTripletStepClusters is gone), then the detachedQuad one.
_LEGACY_LST_SEEDS = ['initialStepSeeds', 'highPtTripletStepSeeds']
_SEED_CONSUMERS = (('newCombinedSeeds', 'seedCollections'), ('ecalDrivenElectronSeeds', 'initialSeedsVector'),
                   ('uncleanedOnlyElectronSeeds', 'initialSeedsVector'))
ELECTRON_SEEDS = dict(pixelHitsOnly=cms.bool(True), oneHitPerLayer=cms.bool(True), maxHits=cms.uint32(8))


def _addWith(process, ref, mods):
    """add mods to every Task that holds the module ref (the reconstruction Tasks hold the electron seeding modules
    directly, not only through electronSeedsSeqTask)"""
    for task in list(process.tasks_().values()):
        if ref.label_() in task.moduleNames():
            task.add(*mods)


def _rewireFullRecoSeedConsumers(process, step='highPtTripletStep'):
    if not hasattr(process, 'electronSeedsSeqTask'):
        return
    seeds = step + 'SeedsForElectrons'
    setattr(process, seeds, getattr(process, step + 'SeedsPixelsOnly').clone(**ELECTRON_SEEDS))
    _addWith(process, process.initialStepSeedClusterMask, [getattr(process, seeds)])
    for label, par in _SEED_CONSUMERS:
        if not hasattr(process, label):
            continue
        mod = getattr(process, label)
        old = _labels(getattr(mod, par))
        if old[:2] != _LEGACY_LST_SEEDS:
            raise RuntimeError('mkSeederOffline: %s.%s does not start with the legacy LST-input seeds: %s' % (label, par, old))
        setattr(mod, par, cms.VInputTag([seeds] + list(getattr(mod, par))[2:]))
    mask = process.initialStepSeedClusterMask
    if mask.type_() != 'SeedClusterRemoverPhase2' or _labels([mask.trajectories]) != ['initialStepSeeds'] or \
            _labels([process.pixelPairStepSeedClusterMask.oldClusterRemovalInfo]) != ['highPtTripletStepSeedClusterMask']:
        raise RuntimeError('mkSeederOffline: unexpected phase-2 electron seed-hit mask chain')
    mask.trajectories = seeds
    mask.oldClusterRemovalInfo = ''
    process.pixelPairStepSeedClusterMask.oldClusterRemovalInfo = 'initialStepSeedClusterMask'
    for task in process.tasks_().values():
        while task.remove(process.highPtTripletStepSeedClusterMask):
            pass


def customizeElectronSeedsWithLegacySeeds(process, step='highPtTripletStep'):
    """Reference option (customise, after the modifier): the electron seeding with the legacy LST-input seeds as in the
    configuration without the seeder; the legacy initialStep + highPtTripletStep seeding (and the seed-hit mask between
    them) run on demand for the electrons only, so the electron inputs are those of .716 / .71601."""
    seeds = step + 'SeedsForElectrons'
    if not hasattr(process, seeds):
        return process
    for label, par in _SEED_CONSUMERS:
        if hasattr(process, label):
            mod = getattr(process, label)
            old = _labels(getattr(mod, par))
            if old[:1] != [seeds]:
                raise RuntimeError('mkSeederOffline: %s.%s is not the seeder-wired list: %s' % (label, par, old))
            setattr(mod, par, cms.VInputTag(_LEGACY_LST_SEEDS + list(getattr(mod, par))[1:]))
    process.initialStepSeedClusterMask.trajectories = 'initialStepSeeds'
    process.initialStepSeedClusterMask.oldClusterRemovalInfo = 'highPtTripletStepClusters'
    process.pixelPairStepSeedClusterMask.oldClusterRemovalInfo = 'highPtTripletStepSeedClusterMask'
    delattr(process, seeds)
    _addWith(process, process.initialStepSeedClusterMask,
             [process.highPtTripletStepSeedClusterMask] + [getattr(process, l) for ls in _LEGACY_SEEDING.values() for l in ls])
    return process
