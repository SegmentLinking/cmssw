# Phase-2 HLT: the LST initial step's mkFit chain on the device with Alpaka, menu labels kept. On with --procModifiers
# trackingMkFitAlpaka, or as this --customise (both on a menu with the mkFit final fit, the default since cms-sw#52751).
# Pixel seeds other than the pixel-track CA's take the same device path when the process schedules a producer of
# their generic device rows, hltInitialStepPixelSeedsDevice (_endToEndFromSeedRows).
# Other pixel seeds without such rows, e.g. the mkFit seeder's TrajectorySeeds (phase2MkSeeder), take the host LST input
# and seed path with the device hits, building, final fit and beam-line states (_hostSeedPath).
# Without scheduled readers of the host hit wrappers, the device EventOfHits' pixel rows are in pixel rechit SoA order
# (pixelRowsFromSoA: no legacy pixel input on the device path); hltMkFitSiPixelHits is then the host map of those rows
# to the legacy pixel rechits (MkFitAlpakaPixelClusterIndexToHit, unscheduled: run for its host readers only).
# The device LST input numbers the pixel tracks on the device as hltPhase2PixelTracks does (hltMkFitPixelTrackCount: the
# host counts of the device pixel tracks) and the seed hand-off leaves the pure-pLS creator refits to the build module's
# LST seed fit: the device path reads no product of the legacy pixel chain (hltSiPixelClusters -> hltSiPixelRecHits ->
# hltMkFitSiPixelHits, hltPhase2PixelTracks); those run only for their other readers.
import FWCore.ParameterSet.Config as cms
from HeterogeneousCore.AlpakaCore.functions import makeSerialClone

ES_LABEL = 'hltMkFitAlpakaES'
# the iteration config of the menu building and fit, which the device ES product is made from
ITERATION_CONFIG = cms.ESInputTag('', 'hltInitialStepTrackCandidatesMkFitConfig')
CPE_ES_LABEL = 'hltMkFitAlpakaFitCpe'
MODULE_TABLE_LABEL = 'MkFitAlpakaHitModuleTable'
OT_CPE_TABLE_LABEL = 'MkFitAlpakaOTCpeTable'
EOH = 'hltMkFitEventOfHits'
BUILD = 'hltInitialStepTrackCandidatesMkFit'
BUILD_DEVICE = 'hltInitialStepTrackCandidatesMkFitDevice'
FIT = 'hltInitialStepTrackCandidatesMkFitFit'
FIT_DEVICE = 'hltInitialStepTrackCandidatesMkFitFitDevice'
PIX_HITS = 'hltMkFitSiPixelHits'
OT_HITS = 'hltMkFitSiPhase2Hits'
OT_DEVICE = 'hltMkFitAlpakaOTRecHits'
OT_CLUSTERS = 'hltSiPhase2Clusters'
OT_RECHITS = 'hltSiPhase2RecHits'
CA_OT = 'hltPhase2OtRecHitsSoA'
PIXEL_TRACKS_CA = 'hltPhase2PixelTracksSoA'
PIXEL_SEEDS = 'hltInitialStepSeeds'
LST_INPUT = 'hltInputLST'
LST_INPUT_DEVICE = 'hltInputLSTDevice'
PIXEL_TRACK_COUNT = 'hltMkFitPixelTrackCount'
LST_SEEDS = 'hltInitialStepTrajectorySeedsLST'
MKFIT_SEEDS = 'hltInitialStepMkFitSeeds'
OUTCONV_STATES = 'hltInitialStepOutConvStates'
DEVICE_PIXEL_SEEDS = 'hltInitialStepPixelSeedsDevice'
SERIAL = 'SerialSync'
# host copies of the menu hit converters and EventOfHits, kept for readers outside the initial step
HOST = 'Host'

# PixelCPEGeneric settings the device CPE implements (interface/fit/CpeGeneric.h; the phase-2 values of
# PixelCPEGeneric_cfi.py). name: (supported value, C++ default when the PSet does not set it)
_CPE_GENERIC_SUPPORTED = {
    'UseErrorsFromTemplates': (True, True), 'TruncatePixelCharge': (False, True),
    'IrradiationBiasCorrection': (False, False), 'DoCosmics': (False, False), 'inflate_errors': (False, False),
    'eff_charge_cut_lowX': (0., 0.), 'eff_charge_cut_lowY': (0., 0.),
    'eff_charge_cut_highX': (1., 1.), 'eff_charge_cut_highY': (1., 1.),
    'size_cutX': (3., 3.), 'size_cutY': (3., 3.),
    'EdgeClusterErrorX': (50., 50.), 'EdgeClusterErrorY': (85., 85.),
    'useLAWidthFromDB': (True, True), 'LoadTemplatesFromDB': (True, True),
}
# the module constants (Lorentz shift / width) come from the PixelCPEFastParams product: both producers must agree
_CPE_LORENTZ_DEFAULTS = {'useLAFromDB': True, 'lAOffset': 0., 'lAWidthBPix': 0., 'lAWidthFPix': 0.,
                         'doLorentzFromAlignment': False, 'useLAWidthFromDB': True, 'Alpha2Order': True}
# parameters of the menu MkFitFitProducer the device fit honours ('config' only when it is ITERATION_CONFIG); any other
# non-default value refuses the swap. The outlier rejection of the MkFitCore final fit (cms-sw#52751: estimateCut,
# maxNumberOfOutliers, maxFractionOutliers) is passed to the device fit.
_FIT_HONOURED = {'tracks', 'eventOfHits', 'mkFitPixelHits', 'pixelCPE', 'candCutSel', 'candMinPtCut',
                 'candMinNHitsCut', 'candMinPtRelaxedCut', 'candMinAbsEtaForRelaxedCut', 'mkFitSilent',
                 'limitConcurrency', 'mightGet', 'estimateCut', 'maxNumberOfOutliers', 'maxFractionOutliers'}
# MkFitProducer building routines the device implements (MkFinderV2p2); its tunings come with the iteration config, so
# the device module needs only the name
_BUILDING_ROUTINES = ('v2p2',)
# plugins that read the hit labels only as MkFitClusterIndexToHit
_INDEX_ONLY_READERS = ('MkFitOutputConverter', 'MkFitOutputTrackConverter', 'MkFitAlpakaBuildProducer@alpaka',
                       'MkFitAlpakaFitDeviceProducer@alpaka')
# readers of the OT hit map that use only its size, never the hits
_HIT_MAP_SIZE_READERS = ('MkFitAlpakaBuildProducer@alpaka', 'MkFitAlpakaFitDeviceProducer@alpaka')
# device products deleted early (RecoTracker/Configuration customiseEarlyDeleteForMkFit): label -> the readers allowed
_EARLY_DELETE_READERS = {EOH: (BUILD_DEVICE, FIT_DEVICE, LST_INPUT_DEVICE, MKFIT_SEEDS),
                         OT_DEVICE: (EOH, LST_INPUT_DEVICE),
                         BUILD_DEVICE: (FIT_DEVICE, BUILD + 'StatusCheck')}
# device readers of the EventOfHits that finish their device work before they end (stream::SynchronizingEDProducer: the
# framework waits for their queue between acquire and produce), so the early deletion after the fit is safe for them
_EOH_SYNCHRONIZING_READERS = ('MkSeederProducer@alpaka',)
# readers outside the initial step that read the device EventOfHits (the seeder) or its pixel index map (the seeder's
# pixel tracks): _keepHostHits leaves them on the device chain
_DEVICE_EOH_READERS = ('MkSeederProducer@alpaka', 'MkSeederPixelTrackProducer')
# parameters that read the CA OT hits and their hitModuleStart (Phase2OTRecHitsSoAConverter, then the device OT rechit
# producer's instance 'ca')
_CA_OT_READER_PARAMETERS = ('trackerRecHitsSoA', 'outerTrackerRecHitSoAConverterSrc')


def _modules(process):
    for modules in (process.producers_(), process.filters_(), process.analyzers_()):
        for label, module in modules.items():
            yield label, module


def _visitTags(pset, path, visit):
    for name in pset.parameterNames_():
        param = getattr(pset, name)
        if isinstance(param, cms.InputTag):
            visit(pset, name, None, param.getModuleLabel(), path + name)
        elif isinstance(param, cms.VInputTag):
            for i, tag in enumerate(param):
                label = tag.getModuleLabel() if isinstance(tag, cms.InputTag) else str(tag).split(':')[0]
                visit(pset, name, i, label, path + name)
        elif isinstance(param, cms.PSet):
            _visitTags(param, path + name + '.', visit)
        elif isinstance(param, cms.VPSet):
            for i, item in enumerate(param):
                _visitTags(item, '%s%s[%d].' % (path, name, i), visit)


def _consumers(process, label, skip=()):
    """Parameters ('module.parameter') of the modules that read module label 'label'."""
    found = []
    for reader, module in _modules(process):
        if reader not in skip:
            _visitTags(module, reader + '.',
                       lambda pset, name, index, tagLabel, where: found.append(where) if tagLabel == label else None)
    return found


def _inSequenceOrTask(process, label):
    holders = list(process.sequences_().values()) + list(process.paths_().values()) + list(process.endpaths_().values())
    for seq in holders:
        if label in seq.moduleNames():
            return True
    return any(label in task.moduleNames() for task in process.tasks_().values())


def _retag(process, label, tag, skip=()):
    """Point every InputTag at module label 'label' to 'tag'."""
    def visit(pset, name, index, tagLabel, where):
        if tagLabel != label:
            return
        new = cms.InputTag(tag.getModuleLabel(), tag.getProductInstanceLabel())
        if index is None:
            setattr(pset, name, new)
        else:
            getattr(pset, name)[index] = new
    for reader, module in _modules(process):
        if reader not in skip:
            _visitTags(module, reader + '.', visit)


def _removeFromDirectSequences(process, module, replacement=None):
    """Remove (or replace) a module only in the sequences that hold it directly: an edit through an outer sequence
    copies the nested sequences, and later edits of the nested ones would then miss the copies."""
    for seq in process.sequences_().values():
        content = seq._seq
        if hasattr(content, '_collection'):
            kids = list(content._collection)
        else:
            kids = [content] if content is not None else []
        if any(kid is module for kid in kids):
            if replacement is not None:
                seq.replace(module, replacement)
            else:
                seq.remove(module)


# ---- checks: the menu modules are inside the configuration the device code reproduces ----
def _checkMkFitBuildConfig(mkf):
    # seedCleaning and removeDuplicates: checked with the iteration config in C++ (checkSupportedBuildConfig)
    want = {'backwardFitInCMSSW': False, 'config': ITERATION_CONFIG}
    bad = []
    routine = mkf.buildingRoutine.value() if hasattr(mkf, 'buildingRoutine') else None
    if routine not in _BUILDING_ROUTINES:
        bad.append('buildingRoutine=%s (supported: %s)' % (routine, ' or '.join(_BUILDING_ROUTINES)))
    for name, supported in want.items():
        have = getattr(mkf, name).value() if hasattr(mkf, name) else None
        if have != (supported.value() if hasattr(supported, 'value') else supported):
            bad.append('%s=%s (supported: %s)' % (name, have, supported))
    if mkf.clustersToSkip.getModuleLabel() != '':
        bad.append('clustersToSkip=%s (supported: empty)' % mkf.clustersToSkip.value())
    if len(mkf.minGoodStripCharge.parameterNames_()) != 0:
        bad.append('minGoodStripCharge set (supported: empty PSet)')
    if bad:
        raise RuntimeError('customizeHLTforMkFitAlpaka: %s is outside the supported configuration: %s'
                           % (mkf.label_(), '; '.join(bad)))


def _menuValue(pset, name, default):
    return getattr(pset, name).value() if hasattr(pset, name) else default


def _checkMkFitFitConfig(menu):
    for name in menu.parameterNames_():
        if name in _FIT_HONOURED:
            continue
        val = getattr(menu, name).value()
        if name == 'config':
            if val == ITERATION_CONFIG.value():
                continue
            raise RuntimeError('customizeHLTforMkFitAlpaka: %s.config = %s, the device fit uses the building\'s %s'
                               % (FIT, val, ITERATION_CONFIG.value()))
        if name == 'storeHitStates':  # copied to the device fit
            continue
        if name == 'validateHitStates':
            if not val:
                continue
            raise RuntimeError('customizeHLTforMkFitAlpaka: %s has validateHitStates = True: the device fit stores the '
                               'smoothed per-hit states only' % FIT)
        raise RuntimeError('customizeHLTforMkFitAlpaka: %s parameter %s = %r is not supported by the device fit'
                           % (FIT, name, val))


def _esByComponentName(process, name, typeSubstr):
    found = [es for es in process.es_producers_().values()
             if typeSubstr in es.type_() and hasattr(es, 'ComponentName') and es.ComponentName.value() == name]
    if len(found) != 1:
        raise RuntimeError('customizeHLTforMkFitAlpaka: expected one %s ES producer with ComponentName %s, found %d'
                           % (typeSubstr, name, len(found)))
    return found[0]


def _checkCpeConfig(process, pixelCPE):
    """The pixel CPE pixelCPE (of the menu fit, or of a seed creator's hit builder) is the PixelCPEGeneric the device code
    implements, and the PixelCPEFastParams producer (the module constants of the device tables) has the same Lorentz
    settings. The C++ side cross-checks the tables per IOV."""
    gen = _esByComponentName(process, pixelCPE, 'PixelCPEGeneric')
    fast = _esByComponentName(process, 'PixelCPEFastParamsPhase2', 'PixelCPEFastParams')

    def val(es, name, default):
        return getattr(es, name).value() if hasattr(es, name) else default

    bad = ['%s=%s (supported %s)' % (name, val(gen, name, default), supported)
           for name, (supported, default) in _CPE_GENERIC_SUPPORTED.items() if val(gen, name, default) != supported]
    bad += ['Lorentz %s: PixelCPEGeneric %s vs PixelCPEFastParamsPhase2 %s'
            % (name, val(gen, name, default), val(fast, name, default))
            for name, default in _CPE_LORENTZ_DEFAULTS.items() if val(gen, name, default) != val(fast, name, default)]
    if bad:
        raise RuntimeError('customizeHLTforMkFitAlpaka: unsupported CPE configuration: %s' % '; '.join(bad))
    return fast


def _checkPixelRecHitsFromSoA(process, eoh):
    """The device hit transform takes row k of a module from SoA row moduleStart + originalId(k): right only if the
    legacy pixel rechits are the legacy copy of the same rechit SoA."""
    rh = getattr(process, eoh.pixelRecHits.getModuleLabel(), None)
    soa = eoh.pixelSoA.getModuleLabel()
    if rh is None or not rh.type_().startswith('SiPixelRecHitFromSoAAlpaka') or \
            rh.pixelRecHitSrc.getModuleLabel().split('@')[0] != soa:
        raise RuntimeError('customizeHLTforMkFitAlpaka: %s must be the legacy copy of %s (found %s)'
                           % (eoh.pixelRecHits.getModuleLabel(), soa, rh.type_() if rh is not None else None))


# ---- the steps, in the order they are applied ----
def _keepHostHits(process):
    """Scheduled modules outside the initial step that read the host mkFit hits or EventOfHits (e.g. the muon mkFit
    building of HLTPhase2L3MuonsIOSequence) read copies of the menu producers instead, made on demand. The initial
    step's own readers are converted or refused by the steps below. Modules that nothing schedules are left as they
    are."""
    labels = (EOH, PIX_HITS, OT_HITS)
    seq = getattr(process, 'HLTInitialStepSequence', None)
    initialStep = set(seq.moduleNames()) if seq is not None else set()
    readers = {}
    for label in labels:
        for where in _consumers(process, label, skip=labels):
            reader = where.split('.')[0]
            if reader in initialStep or reader in (BUILD, FIT) or not _inSequenceOrTask(process, reader):
                continue
            if getattr(process, reader).type_() in _DEVICE_EOH_READERS:
                continue
            if label == EOH or getattr(process, reader).type_() not in _INDEX_ONLY_READERS:
                readers.setdefault(reader, set())
    if not readers:
        return
    for reader in readers:
        _visitTags(getattr(process, reader), reader + '.',
                   lambda pset, name, index, tagLabel, where: readers[where.split('.')[0]].add(tagLabel)
                   if tagLabel in labels else None)
    needed = set().union(*readers.values())
    if EOH in needed:  # the EventOfHits reads both hit collections
        needed |= {PIX_HITS, OT_HITS}

    def toHost(pset, name, index, tagLabel, where):
        if tagLabel not in needed:
            return
        old = getattr(pset, name) if index is None else getattr(pset, name)[index]
        new = cms.InputTag(tagLabel + HOST, cms.InputTag(str(old.value() if hasattr(old, 'value') else old))
                           .getProductInstanceLabel())
        if index is None:
            setattr(pset, name, new)
        else:
            getattr(pset, name)[index] = new

    task = cms.Task()
    for label in sorted(needed):
        clone = getattr(process, label).clone()
        _visitTags(clone, label + HOST + '.', toHost)
        setattr(process, label + HOST, clone)
        task.add(clone)
    process.hltMkFitHostHitsTask = task
    holders = list(process.sequences_().values()) + list(process.paths_().values())
    for reader in readers:
        module = getattr(process, reader)
        _visitTags(module, reader + '.', toHost)
        for holder in holders:  # the holders of the reader itself, so that the copies run where it runs
            content = holder._seq
            kids = list(content._collection) if hasattr(content, '_collection') else [content]
            if any(kid is module for kid in kids):
                holder.associate(task)
        for other in process.tasks_().values():
            if reader in other.moduleNames():
                other.add(task)


def _swapBuild(process):
    """Device EventOfHits and device building; the menu building module leaves the menu and a status check of the
    device building takes its place."""
    menuEOH = getattr(process, EOH)
    menuBuild = getattr(process, BUILD)
    if menuEOH.type_() != 'MkFitEventOfHitsProducer' or menuBuild.type_() != 'MkFitProducer':
        raise RuntimeError('customizeHLTforMkFitAlpaka: expected the mkFit-fit menu modules %s/%s, found %s/%s'
                           % (EOH, BUILD, menuEOH.type_(), menuBuild.type_()))
    _checkMkFitBuildConfig(menuBuild)
    # the C++ default of MkFitEventOfHitsProducer is True
    if not hasattr(menuEOH, 'useStripStripQualityDB') or menuEOH.useStripStripQualityDB.value():
        raise RuntimeError('customizeHLTforMkFitAlpaka: %s.useStripStripQualityDB must be False (no strip quality DB '
                           'on the device)' % EOH)
    if not hasattr(process, 'hltMkFitAlpakaESProducer'):
        process.hltMkFitAlpakaESProducer = cms.ESProducer(
            'MkFitAlpakaESProducer@alpaka', ComponentName=cms.string(ES_LABEL),
            iterationConfig=ITERATION_CONFIG)

    setattr(process, EOH, cms.EDProducer('MkFitAlpakaEventOfHitsProducer@alpaka',
                                         usePixelQualityDB=cms.bool(menuEOH.usePixelQualityDB.value()),
                                         esData=cms.ESInputTag('', ES_LABEL)))
    skip = menuBuild.clustersToSkip
    # the seed states come from the TrajectorySeeds the menu's mkFit seeds are made from
    menuSeeds = getattr(process, menuBuild.seeds.getModuleLabel())
    if menuSeeds.type_() != 'MkFitSeedConverter':
        raise RuntimeError('customizeHLTforMkFitAlpaka: %s is a %s, expected MkFitSeedConverter'
                           % (menuBuild.seeds.getModuleLabel(), menuSeeds.type_()))
    setattr(process, BUILD_DEVICE, cms.EDProducer('MkFitAlpakaBuildProducer@alpaka',
                                                  seeds=cms.InputTag(menuBuild.seeds.value()),
                                                  trajectorySeeds=cms.InputTag(menuSeeds.seeds.value()),
                                                  nPixelHits=cms.InputTag(EOH, 'nPixel'),
                                                  eventOfHits=cms.InputTag(EOH),
                                                  esData=cms.ESInputTag('', ES_LABEL),
                                                  removeDuplicates=cms.bool(menuBuild.removeDuplicates.value()),
                                                  # the C++ configuration check sees the menu values too
                                                  clustersToSkip=cms.InputTag(skip.getModuleLabel(),
                                                                              skip.getProductInstanceLabel(),
                                                                              skip.getProcessName()),
                                                  buildingRoutine=cms.string(menuBuild.buildingRoutine.value()),
                                                  seedCleaning=cms.bool(menuBuild.seedCleaning.value()),
                                                  backwardFitInCMSSW=cms.bool(menuBuild.backwardFitInCMSSW.value()),
                                                  # backward-search gate: the beam spot of the menu EventOfHits
                                                  beamSpot=cms.InputTag(menuEOH.beamSpot.value())))
    chk = cms.EDAnalyzer('MkFitAlpakaStatusCheck', src=cms.InputTag(BUILD_DEVICE), requireClean=cms.bool(False))
    setattr(process, BUILD + 'StatusCheck', chk)
    _removeFromDirectSequences(process, menuBuild, chk)
    delattr(process, BUILD)
    process.hltMkFitAlpakaTask = cms.Task(getattr(process, BUILD_DEVICE))
    process.HLTInitialStepSequence.associate(process.hltMkFitAlpakaTask)


def _deviceFit(process):
    """The device mkFit final fit on the building output, with the PixelCPEGeneric track-angle CPE."""
    # the menus define the fit module either way; hltInitialStepTracks converts its output unless trackingCKFFit
    tracks = getattr(process, 'hltInitialStepTracks', None)
    if not hasattr(process, FIT) or tracks is None or not hasattr(tracks, 'src') or \
            tracks.src.getModuleLabel() != FIT:
        raise RuntimeError('customizeHLTforMkFitAlpaka: hltInitialStepTracks does not convert %s (the mkFit '
                           'final fit needed: no trackingCKFFit)' % FIT)
    menu = getattr(process, FIT)
    if menu.type_() != 'MkFitFitProducer':
        raise RuntimeError('customizeHLTforMkFitAlpaka: expected MkFitFitProducer as %s, found %s'
                           % (FIT, menu.type_()))
    _checkMkFitFitConfig(menu)
    fast = _checkCpeConfig(process, menu.pixelCPE.value())
    _swapBuild(process)
    if not hasattr(process, 'hltMkFitAlpakaFitCpeESProducer'):
        process.hltMkFitAlpakaFitCpeESProducer = cms.ESProducer(
            'MkFitAlpakaFitCpeESProducer@alpaka', ComponentName=cms.string(CPE_ES_LABEL),
            cpeFastParams=cms.string(fast.ComponentName.value()))
    # the clusters of the mkFit pixel hits (hit row = cluster key) and the cluster SoA they are made from
    clusters = cms.InputTag(getattr(process, PIX_HITS).clusters.getModuleLabel())
    clusterModule = getattr(process, clusters.getModuleLabel(), None)
    if not hasattr(clusterModule, 'src'):
        raise RuntimeError('customizeHLTforMkFitAlpaka: %s is not made from a pixel cluster SoA' % clusters.value())
    dev = cms.EDProducer('MkFitAlpakaFitDeviceProducer@alpaka', tracks=cms.InputTag(BUILD_DEVICE),
                         eventOfHits=cms.InputTag(EOH), nPixelHits=cms.InputTag(EOH, 'nPixel'),
                         esData=cms.ESInputTag('', ES_LABEL), candCutSel=menu.candCutSel,
                         candMinPtCut=menu.candMinPtCut, candMinNHitsCut=menu.candMinNHitsCut,
                         candMinPtRelaxedCut=menu.candMinPtRelaxedCut,
                         candMinAbsEtaForRelaxedCut=menu.candMinAbsEtaForRelaxedCut,
                         estimateCut=cms.double(_menuValue(menu, 'estimateCut', 20.)),
                         maxNumberOfOutliers=cms.int32(_menuValue(menu, 'maxNumberOfOutliers', 3)),
                         maxFractionOutliers=cms.double(_menuValue(menu, 'maxFractionOutliers', 0.3)),
                         cpe=cms.bool(True),
                         storeHitStates=cms.bool(getattr(menu, 'storeHitStates', cms.bool(False)).value()),
                         cpeTables=cms.string(CPE_ES_LABEL), pixelClusters=clusters,
                         pixelClustersSoA=cms.InputTag(clusterModule.src.getModuleLabel()))
    setattr(process, FIT_DEVICE, dev)
    process.hltMkFitAlpakaTask.add(dev)
    delattr(process, FIT)
    return menu.pixelCPE.value()


def _caPixelSeeds(process):
    """True if the LST input reads the seeds of the pixel-track CA (hltInitialStepSeeds), which hltInputLSTDevice
    reproduces on the device; other pixel seeds (e.g. the mkFit seeder's, phase2MkSeeder) take the host seed path."""
    seeds = [t.getModuleLabel() if isinstance(t, cms.InputTag) else str(t).split(':')[0]
             for t in getattr(process, LST_INPUT).pixelSeeds]
    return seeds == [PIXEL_SEEDS]


def _deviceHits(process, keepHostConverters=False):
    """Device hit input: the EventOfHits builds its hits from the pixel rechit SoA and the device OT rechits (made from
    the OT clusters); the RecoTracker/MkFit OT hit converter is replaced by an index-only map of the legacy OT rechits
    under the same label. Without scheduled readers of the host hit wrappers, the pixel rows are in pixel rechit SoA order
    (pixelRowsFromSoA: no legacy pixel input on the device path; the pixel map comes from a host module,
    _pixelIndexFromEventOfHits) and the device readers of the rows' pixel clusters take them from the same SoA."""
    eoh = getattr(process, EOH)
    pix, ot = getattr(process, PIX_HITS), getattr(process, OT_HITS)
    if pix.type_() != 'MkFitSiPixelHitConverter' or ot.type_() != 'MkFitPhase2HitConverter':
        raise RuntimeError('customizeHLTforMkFitAlpaka: expected the RecoTracker/MkFit hit converters, found %s/%s'
                           % (pix.type_(), ot.type_()))
    if ot.hits.getModuleLabel() != OT_RECHITS or ot.clusters.getModuleLabel() != OT_CLUSTERS:
        raise RuntimeError('customizeHLTforMkFitAlpaka: %s reads %s/%s'
                           % (OT_HITS, ot.hits.value(), ot.clusters.value()))
    setattr(process, OT_DEVICE, cms.EDProducer('MkFitAlpakaOTRecHitsProducer@alpaka', src=cms.InputTag(OT_CLUSTERS),
                                               cpeTable=cms.string(OT_CPE_TABLE_LABEL)))
    process.hltMkFitAlpakaTask.add(getattr(process, OT_DEVICE))
    if not hasattr(process, 'hltMkFitAlpakaOTCpeTableESProducer'):
        process.hltMkFitAlpakaOTCpeTableESProducer = cms.ESProducer(
            'MkFitAlpakaOTCpeTableESProducer@alpaka', ComponentName=cms.string(OT_CPE_TABLE_LABEL),
            Phase2StripCPE=getattr(process, OT_RECHITS).Phase2StripCPE)
    if not hasattr(process, 'hltMkFitAlpakaHitModuleTableESProducer'):
        process.hltMkFitAlpakaHitModuleTableESProducer = cms.ESProducer(
            'MkFitAlpakaEventOfHitsModuleTableESProducer@alpaka', ComponentName=cms.string(MODULE_TABLE_LABEL))
    eoh.moduleTable = cms.string(MODULE_TABLE_LABEL)
    rechits = getattr(process, pix.hits.getModuleLabel(), None)
    eoh.pixelSoA = cms.InputTag(rechits.pixelRecHitSrc.getModuleLabel().split('@')[0]
                                if hasattr(rechits, 'pixelRecHitSrc') else '')
    eoh.pixelRecHits = cms.InputTag(pix.hits.getModuleLabel())
    eoh.pixelClusters = cms.InputTag(pix.clusters.getModuleLabel())
    eoh.otSoA = cms.InputTag(OT_DEVICE)
    eoh.otClusters = cms.InputTag(OT_CLUSTERS)
    _checkPixelRecHitsFromSoA(process, eoh)
    if keepHostConverters:
        # the host seed path reads the host MkFitHitWrappers (seed converters): the menu converters stay
        return
    setattr(process, OT_HITS, cms.EDProducer('MkFitAlpakaPhase2ClusterIndexToHit', hits=cms.InputTag(OT_RECHITS)))
    # scheduled readers only (e.g. the host seed converters of other pixel seeds may be defined but not scheduled)
    bad = ['%s (%s)' % (where, getattr(process, where.split('.')[0]).type_())
           for hits in (PIX_HITS, OT_HITS) for where in _consumers(process, hits)
           if getattr(process, where.split('.')[0]).type_() not in _INDEX_ONLY_READERS
           and _inSequenceOrTask(process, where.split('.')[0])]
    if bad:
        raise RuntimeError('customizeHLTforMkFitAlpaka: modules that need the host MkFitHitWrapper read %s/%s: %s'
                           % (PIX_HITS, OT_HITS, bad))
    eoh.pixelRowsFromSoA = cms.bool(True)
    # the device fit's CPE, the build module's seed fit CPE and other device readers of the EventOfHits with a 'pixelSoA'
    # parameter (e.g. the mkFit seeder) read the rows' clusters from the SoA
    for label in [FIT_DEVICE] + sorted(set(c.split('.')[0] for c in _consumers(process, EOH, skip=(EOH,)))):
        if hasattr(getattr(process, label), 'pixelSoA') or label in (FIT_DEVICE, BUILD_DEVICE):
            getattr(process, label).pixelSoA = eoh.pixelSoA


def _outputConversion(process, pixelCPE):
    """hltInitialStepTracks: one host conversion of the device fit's TrackSoA to reco::Track
    (MkFitOutputTrackConverter leaves the menu)."""
    menuConv = process.hltInitialStepTracks
    if menuConv.type_() != 'MkFitOutputTrackConverter':
        raise RuntimeError('customizeHLTforMkFitAlpaka: hltInitialStepTracks is %s, expected MkFitOutputTrackConverter'
                           % menuConv.type_())
    storeHitStates = getattr(process, FIT_DEVICE).storeHitStates.value()
    if menuConv.trajectoryInEvent.value() and not storeHitStates:
        raise RuntimeError('customizeHLTforMkFitAlpaka: hltInitialStepTracks.trajectoryInEvent needs the per-hit '
                           'states of the fit (%s.storeHitStates = True)' % FIT)
    if menuConv.src.getModuleLabel() != FIT:
        raise RuntimeError('customizeHLTforMkFitAlpaka: hltInitialStepTracks.src is %s' % menuConv.src.value())
    ttrhBuilder = getattr(menuConv, 'ttrhBuilder', None)
    if ttrhBuilder is not None:
        # the device conversion uses the device fit's pixel CPE and the CPE of the legacy OT rechits
        builder = _esByComponentName(process, ttrhBuilder.getDataLabel(), 'TkTransientTrackingRecHitBuilder')
        if (builder.PixelCPE.value() != pixelCPE
                or builder.Phase2StripCPE.value() != process.hltSiPhase2RecHits.Phase2StripCPE.getDataLabel()):
            raise RuntimeError('customizeHLTforMkFitAlpaka: hltInitialStepTracks.ttrhBuilder = %s is not supported'
                               % ttrhBuilder.value())
    process.hltInitialStepTracks = cms.EDProducer(
        'MkFitAlpakaOutputTrackConverter',
        tracks=cms.InputTag(FIT_DEVICE), status=cms.InputTag(FIT_DEVICE),
        hitStates=cms.InputTag(FIT_DEVICE if storeHitStates else ''),
        mkFitPixelHits=menuConv.mkFitPixelHits, mkFitStripHits=menuConv.mkFitStripHits, seeds=menuConv.seeds,
        propagatorAlong=menuConv.propagatorAlong, propagatorOpposite=menuConv.propagatorOpposite,
        qualityMaxInvPt=menuConv.qualityMaxInvPt, qualityMinTheta=menuConv.qualityMinTheta,
        qualityMaxR=menuConv.qualityMaxR, qualityMaxZ=menuConv.qualityMaxZ,
        qualityMaxPosErr=menuConv.qualityMaxPosErr, qualitySignPt=menuConv.qualitySignPt,
        NavigationSchool=menuConv.NavigationSchool, measurementTrackerEvent=menuConv.measurementTrackerEvent,
        algorithmName=menuConv.algorithmName, beamSpot=menuConv.beamSpot, trajectoryInEvent=menuConv.trajectoryInEvent)


def _pixelIndexFromEventOfHits(process):
    """The pixel MkFitClusterIndexToHit of the EventOfHits' pixel rows. Rows in pixel rechit SoA order: from
    MkFitAlpakaPixelClusterIndexToHit under the converter's label, unscheduled (only its host readers wait for the legacy
    rechits). Legacy row order: from the EventOfHits (filled in its pass over the legacy pixel rechits), the menu pixel
    hit converter leaves the menu."""
    eoh = getattr(process, EOH)
    pix = getattr(process, PIX_HITS)
    if eoh.pixelRecHits.getModuleLabel() != pix.hits.getModuleLabel():
        raise RuntimeError('customizeHLTforMkFitAlpaka: %s reads %s, %s reads %s'
                           % (EOH, eoh.pixelRecHits.getModuleLabel(), PIX_HITS, pix.hits.getModuleLabel()))
    if getattr(eoh, 'pixelRowsFromSoA', cms.bool(False)).value():
        _removeFromDirectSequences(process, pix)
        for task in process.tasks_().values():
            task.remove(pix)
        setattr(process, PIX_HITS, cms.EDProducer('MkFitAlpakaPixelClusterIndexToHit', pixelSoA=eoh.pixelSoA,
                                                  pixelRecHits=pix.hits))
        process.hltMkFitAlpakaTask.add(getattr(process, PIX_HITS))

        # readers of the EventOfHits' own map (e.g. the mkFit seeder's host conversions) read this one
        def visit(pset, name, index, tagLabel, where):
            tag = getattr(pset, name) if index is None else getattr(pset, name)[index]
            if tagLabel != EOH or not isinstance(tag, cms.InputTag) or tag.getProductInstanceLabel() != 'pixelIndexToHit':
                return
            if index is None:
                setattr(pset, name, cms.InputTag(PIX_HITS))
            else:
                getattr(pset, name)[index] = cms.InputTag(PIX_HITS)
        for reader, module in _modules(process):
            _visitTags(module, reader + '.', visit)
        return
    eoh.producePixelIndexToHit = cms.bool(True)
    _retag(process, PIX_HITS, cms.InputTag(EOH, 'pixelIndexToHit'), skip=(PIX_HITS,))
    left = _consumers(process, PIX_HITS, skip=(PIX_HITS,))
    if left:
        raise RuntimeError('customizeHLTforMkFitAlpaka: readers of %s left: %s' % (PIX_HITS, left))
    delattr(process, PIX_HITS)


def _earlyDelete(process):
    """The device EventOfHits, OT rechit SoA and building TrackSoA are deleted early (customiseEarlyDeleteForMkFit).
    Their last readers (the fit, the EventOfHits, the LST input) make the allocation queue (the producer's 'queue'
    product) wait for their reads."""
    getattr(process, FIT_DEVICE).eventOfHitsQueue = cms.InputTag(EOH, 'queue')
    getattr(process, FIT_DEVICE).tracksQueue = cms.InputTag(BUILD_DEVICE, 'queue')
    getattr(process, EOH).otSoAQueue = cms.InputTag(OT_DEVICE, 'queue')
    # made on demand once the seeds exist (unscheduled), as is the OT SoA it reads: both then live only while mkFit runs
    # (the SerialSync clones; the device chain reads both before LST, _lstInputDevice)
    eoh = getattr(process, EOH)
    eoh.seeds = getattr(process, BUILD_DEVICE).seeds
    getattr(process, OT_DEVICE).seeds = eoh.seeds
    _removeFromDirectSequences(process, eoh)
    process.hltMkFitAlpakaTask.add(eoh)


def _checkEarlyDeleteReaders(process):
    """The early-deleted device products have no readers beyond the ones that order their release."""
    for label, readers in _EARLY_DELETE_READERS.items():
        tags = {}
        for reader, module in _modules(process):
            _visitTags(module, reader + '.', lambda pset, name, index, tagLabel, where: tags.update(
                {where: (getattr(pset, name) if index is None else getattr(pset, name)[index])})
                if tagLabel == label else None)
        others = [where for where, tag in tags.items() if where.split('.')[0] not in readers
                  and not (label == EOH and getattr(process, where.split('.')[0]).type_() in _EOH_SYNCHRONIZING_READERS)
                  and _inSequenceOrTask(process, where.split('.')[0])
                  and cms.InputTag(str(tag.value() if hasattr(tag, 'value') else tag)).getProductInstanceLabel() == '']
        if others:
            raise RuntimeError('customizeHLTforMkFitAlpaka: %s has other readers %s' % (label, others))


def _serialSyncClones(process):
    """With procModifier alpakaValidationHLT: SerialSync clones of the device chain, fed by the SerialSync LST seeds, in
    HLTInitialStepSequenceSerialSync, and a comparison of hltInitialStepTracks with their SerialSync copy."""
    seq = getattr(process, 'HLTInitialStepSequenceSerialSync', None)
    lstSeeds = process.hltInitialStepTracks.seeds.getModuleLabel()
    if seq is None or lstSeeds + SERIAL not in seq.moduleNames():
        return
    mkFitSeeds = getattr(process, BUILD_DEVICE).seeds.getModuleLabel()
    serial = {label: label + SERIAL for label in (lstSeeds, mkFitSeeds, OT_DEVICE, EOH, BUILD_DEVICE, FIT_DEVICE)}

    def toSerial(pset, name, index, tagLabel, where):
        if tagLabel not in serial:
            return
        old = getattr(pset, name) if index is None else getattr(pset, name)[index]
        new = cms.InputTag(serial[tagLabel], cms.InputTag(str(old.value() if hasattr(old, 'value') else old))
                           .getProductInstanceLabel())
        if index is None:
            setattr(pset, name, new)
        else:
            getattr(pset, name)[index] = new

    task = cms.Task()
    for label in (mkFitSeeds, OT_DEVICE, EOH, BUILD_DEVICE, FIT_DEVICE, 'hltInitialStepTracks'):
        module = getattr(process, label)
        clone = makeSerialClone(module) if module.type_().endswith('@alpaka') else module.clone()
        _visitTags(clone, label + SERIAL + '.', toSerial)
        setattr(process, label + SERIAL, clone)
        if label in (OT_DEVICE, EOH, BUILD_DEVICE, FIT_DEVICE):
            task.add(clone)
    process.hltMkFitAlpakaSerialSyncTask = task
    seq += getattr(process, mkFitSeeds + SERIAL)
    seq += process.hltInitialStepTracksSerialSync
    seq.associate(task)
    if hasattr(process, 'hltInitialStepSeedsTrackToTrackSerialSync') and hasattr(process, 'HLTDQMTrackReconstruction'):
        process.hltInitialStepTracksTrackToTrackSerialSync = process.hltInitialStepSeedsTrackToTrackSerialSync.clone(
            monitoredTrack='hltInitialStepTracks', referenceTrack='hltInitialStepTracksSerialSync',
            topDirName='HLT/HeterogeneousComparisons/initialStepTracks')
        process.HLTDQMTrackReconstruction += process.hltInitialStepTracksTrackToTrackSerialSync

def _onDemand(process, module):
    """A menu module the device chain replaces: out of the sequences, in the device task, so that it runs only if a
    remaining reader (validation) asks for it."""
    _removeFromDirectSequences(process, module)
    process.hltMkFitAlpakaTask.add(module)


def _otRecHitsForCAAndLST(process):
    """The device OT rechits also feed the CA OT layers (in place of Phase2OTRecHitsSoAConverter) and the LST input;
    the legacy OT rechit producer leaves the menu and its readers make their few OT hits on demand from the clusters."""
    ca = getattr(process, CA_OT)
    if not ca.type_().startswith('Phase2OTRecHitsSoAConverter'):
        raise RuntimeError('customizeHLTforMkFitAlpaka: %s is %s, expected Phase2OTRecHitsSoAConverter'
                           % (CA_OT, ca.type_()))
    ot = getattr(process, OT_DEVICE)
    ot.produceCAHits = cms.bool(True)
    ot.beamSpot = ca.beamSpot
    ot.pixelRecHitSoASource = ca.pixelRecHitSoASource
    # read before LST (the LST input): no scheduling on the mkFit seeds
    ot.seeds = cms.InputTag('')
    for label, module in process.producers_().items():
        for name in _CA_OT_READER_PARAMETERS:
            if hasattr(module, name) and getattr(module, name).getModuleLabel() == CA_OT:
                setattr(module, name, cms.InputTag(OT_DEVICE, 'ca'))
    for seq in process.sequences_().values():
        seq.remove(ca)
    for task in process.tasks_().values():
        task.remove(ca)
    delattr(process, CA_OT)
    _otHitsOnDemand(process)


def _otHitsOnDemand(process):
    """The mkFit OT hit map becomes a size-only map of the OT clusters; its readers and the pixel tracks' OT extension
    make their few OT hits on demand from the clusters, so that the legacy OT rechit producer can leave the menu."""
    cpe = getattr(process, OT_RECHITS).Phase2StripCPE
    setattr(process, OT_HITS, cms.EDProducer('MkFitAlpakaPhase2ClusterIndexToHit',
                                             sizeFromClusters=cms.InputTag(OT_CLUSTERS)))
    # the OT hit map is now a size-only map: every reader that dereferences it makes its OT hits on demand (the
    # SerialSync clones included)
    for where in _consumers(process, OT_HITS, skip=(OT_HITS,)):
        module = getattr(process, where.split('.')[0])
        if module.type_() == 'MkFitAlpakaOutputTrackConverter':
            module.otClustersOnDemand = cms.InputTag(OT_CLUSTERS)
            module.Phase2StripCPE = cpe
        elif module.type_() not in _HIT_MAP_SIZE_READERS and _inSequenceOrTask(process, where.split('.')[0]):
            raise RuntimeError('customizeHLTforMkFitAlpaka: %s reads the OT hits of %s and cannot make them on demand'
                               % (where, OT_HITS))
    for label, module in process.producers_().items():
        if module.type_() == 'PixelTrackProducerFromSoAAlpaka' and module.useOTExtension.value() \
                and module.outerTrackerRecHitSrc.getModuleLabel() == OT_RECHITS:
            module.otClustersOnDemand = cms.InputTag(OT_CLUSTERS)
            module.Phase2StripCPE = cpe
            module.outerTrackerRecHitSrc = cms.InputTag('')


def _creatorSettings(process, pset, what):
    """The settings of a host seed creator that the device creator fit takes: its SeedCreatorPSet's MinOneOverPtError and
    OriginTransverseErrorMultiplier, and the MaxDPhi of its propagator."""
    if hasattr(pset, 'refToPSet_'):
        pset = getattr(process, pset.refToPSet_.value())
    if (pset.ComponentName.value() != 'SeedFromConsecutiveHitsCreator' or pset.forceKinematicWithRegionDirection.value()
            or pset.magneticField.value() != ''):
        raise RuntimeError('customizeHLTforMkFitAlpaka: seed creator of %s not supported' % what)
    props = [es for es in process.es_producers_().values() if es.type_() == 'PropagatorWithMaterialESProducer'
             and es.ComponentName.value() == pset.propagator.value()]
    if len(props) != 1:
        raise RuntimeError('customizeHLTforMkFitAlpaka: propagator %s of %s not found' % (pset.propagator.value(), what))
    # the device fit propagates along the momentum with mkFit's helix, field and material (doc/DEVIATIONS.txt)
    prop = props[0]
    if (prop.useRungeKutta.value() or prop.PropagationDirection.value() != 'alongMomentum'
            or prop.SimpleMagneticField.value() != '' or prop.ptMin.value() > 0):
        raise RuntimeError('customizeHLTforMkFitAlpaka: propagator %s of %s not supported'
                           % (prop.ComponentName.value(), what))
    return dict(seedCreatorMinOneOverPtError=cms.double(pset.MinOneOverPtError.value()),
                seedCreatorOriginTransverseErrorMultiplier=cms.double(pset.OriginTransverseErrorMultiplier.value()),
                seedPropagatorMaxDPhi=cms.double(props[0].MaxDPhi.value()))


def _pixelSeedsUseAllHits(process):
    """Whether the host pixel seeds are made from all the hits of a pixel track, as the device LST input fits them:
    removeOTRechits keeps the pixel hits and the P-sensor hits of the TOB PS modules, i.e. all the hits of tracks that
    do not expand vector hits (includeFourthHit is then ignored); without it includeFourthHit decides."""
    seeds = getattr(process, PIXEL_SEEDS)
    expandVectorHits = getattr(process.hltPhase2PixelTracks, 'expandVectorHits', cms.bool(False)).value()
    if seeds.removeOTRechits.value():
        return not expandVectorHits
    return seeds.includeFourthHit.value()


def _deviceSeedRows(process):
    """True if the LST input reads pixel seeds other than the pixel-track CA's and the process schedules a producer of
    their generic device rows labelled hltInitialStepPixelSeedsDevice: those seeds then take the device path."""
    seeds = [t.getModuleLabel() if isinstance(t, cms.InputTag) else str(t).split(':')[0]
             for t in getattr(process, LST_INPUT).pixelSeeds]
    return seeds != [PIXEL_SEEDS] and hasattr(process, DEVICE_PIXEL_SEEDS) and \
        _inSequenceOrTask(process, DEVICE_PIXEL_SEEDS)


def _lstInputDeviceFromSeeds(process):
    """hltInputLSTDevice from the generic device pixel seed rows (hltInitialStepPixelSeedsDevice) in place of
    hltInputLST and the host pixel seeds: the pLS from the rows' states (with the rows' optional 'plsStates': the state
    each pLS starts from, hltInputLST's stateAtLastPixelHit), the OT rows from the device OT rechits; the build module
    and the hand-off take the rows as the pixel seed states."""
    menuInput = getattr(process, LST_INPUT)
    rows = getattr(process, DEVICE_PIXEL_SEEDS)

    def opt(module, name, default):
        return getattr(module, name).value() if hasattr(module, name) else default

    atLastPixel = opt(menuInput, 'stateAtLastPixelHit', False)
    maxPt = opt(menuInput, 'stateAtLastPixelHitMaxPt', 0.)
    if atLastPixel != opt(rows, 'stateAtLastPixelHit', False) or (
            atLastPixel and maxPt != opt(rows, 'stateAtLastPixelHitMaxPt', 0.)):
        raise RuntimeError('customizeHLTforMkFitAlpaka: the stateAtLastPixelHit settings of %s and %s differ'
                           % (LST_INPUT, DEVICE_PIXEL_SEEDS))
    dev = cms.EDProducer('MkFitAlpakaLstInputProducer@alpaka',
                         ptCut=menuInput.ptCut,
                         otSoA=cms.InputTag(OT_DEVICE),
                         otSoAQueue=cms.InputTag(OT_DEVICE, 'queue'),
                         otClusters=cms.InputTag(OT_CLUSTERS),
                         beamSpot=menuInput.beamSpot,
                         esData=cms.ESInputTag('', ES_LABEL),
                         pixelSeeds=cms.InputTag(DEVICE_PIXEL_SEEDS),
                         pixelSeedsPLSStates=cms.InputTag(DEVICE_PIXEL_SEEDS, 'plsStates') if atLastPixel
                         else cms.InputTag(''))
    setattr(process, LST_INPUT_DEVICE, dev)
    # read before LST: no scheduling on the mkFit seeds
    getattr(process, EOH).seeds = cms.InputTag('')
    seq = process.HLTInitialStepSequence
    seq.insert(seq.index(menuInput), dev)
    _onDemand(process, menuInput)
    process.hltLST.lstInput = LST_INPUT_DEVICE
    build = getattr(process, BUILD_DEVICE)
    build.pixelSeedStates = cms.InputTag(LST_INPUT_DEVICE, 'pixelSeedStates')
    # DEVIATION: no seed cleaner on the device, so these seeds are built without the iteration's seed cleaner (the CA
    # seeds' iteration has none)
    build.seedCleaning = cms.bool(False)


def _lstInputDevice(process):
    """hltInputLSTDevice replaces hltInputLST and the host pixel seeds: the pLS parameters from the device fit of the
    pixel-track hits (the host seed creator's structure, then the beam-line PCA), the OT rows from the device OT
    rechits; the build module takes the pixel seed states from the device."""
    seeds = getattr(process, PIXEL_SEEDS)
    allHits = _pixelSeedsUseAllHits(process)
    tracks = process.hltPhase2PixelTracks
    menuInput = getattr(process, LST_INPUT)
    pixelSeeds = [tag.value() if isinstance(tag, cms.InputTag) else str(tag) for tag in menuInput.pixelSeeds]
    if (not tracks.useOTExtension.value() or tracks.minQuality.value() != 'tight'
            or pixelSeeds != [PIXEL_SEEDS]):
        raise RuntimeError('customizeHLTforMkFitAlpaka: hltPhase2PixelTracks (useOTExtension, minQuality tight) or %s '
                           '(pixelSeeds = %s) not supported' % (LST_INPUT, PIXEL_SEEDS))
    if (seeds.type_() != 'SeedGeneratorFromProtoTracksEDProducer' or seeds.useProtoTrackKinematics.value()
            or not allHits or seeds.produceComplement.value() or seeds.usePV.value()
            or seeds.InputVertexCollection.value() not in ('', '""') or not seeds.useEventsWithNoVertex.value()
            or seeds.InputCollection.value() != 'hltPhase2PixelTracks'):
        raise RuntimeError('customizeHLTforMkFitAlpaka: %s configuration not supported' % PIXEL_SEEDS)
    ca = getattr(process, PIXEL_TRACKS_CA)
    if not ca.type_().startswith('CAHitNtupletAlpaka'):
        raise RuntimeError('customizeHLTforMkFitAlpaka: %s is not the pixel-track CA' % PIXEL_TRACKS_CA)
    eoh = getattr(process, EOH)
    dev = cms.EDProducer('MkFitAlpakaLstInputProducer@alpaka',
                         ptCut=menuInput.ptCut,
                         otSoA=cms.InputTag(OT_DEVICE),
                         otSoAQueue=cms.InputTag(OT_DEVICE, 'queue'),
                         otClusters=cms.InputTag(OT_CLUSTERS),
                         pixelRecHits=tracks.pixelRecHitLegacySrc,
                         otRecHitsSoA=cms.InputTag(OT_DEVICE, 'ca'),
                         pixelTracks=cms.InputTag('hltPhase2PixelTracks'),
                         pixelTracksSoA=process.hltPhase2PixelTracks.trackSrc,
                         beamSpot=menuInput.beamSpot,
                         eventOfHits=cms.InputTag(EOH),
                         pixelSrcRows=cms.InputTag(EOH, 'pixelSrcRows'),
                         esData=cms.ESInputTag('', ES_LABEL),
                         otCAKeyStart=cms.InputTag(OT_DEVICE, 'caKeyStart'),
                         **_creatorSettings(process, seeds.SeedCreatorPSet, PIXEL_SEEDS))
    setattr(process, LST_INPUT_DEVICE, dev)
    eoh.producePixelSrcRows = cms.bool(True)
    if getattr(eoh, 'pixelRowsFromSoA', cms.bool(False)).value():
        # the EventOfHits' pixel rows are the SoA rows: pixelSrcRows is the exact identity, no legacy pixel rechits
        dev.pixelRecHits = cms.InputTag('')
    # the pixel tracks' index (seedIdx = the hltPhase2PixelTracks index) made on the device when the converter's
    # selection is the one emulated (quality >= tight as the LST input's, every such finite track converted)
    if (tracks.type_() == 'PixelTrackProducerFromSoAAlpaka' and tracks.trackSrc.value() == dev.pixelTracksSoA.value()
            and getattr(tracks, 'minQuality', cms.string('loose')).value() == 'tight'
            and getattr(tracks, 'minNumberOfHits', cms.int32(0)).value() <= 3
            and getattr(tracks, 'minNumberOfPixelHits', cms.int32(0)).value() <= 0
            and not getattr(tracks, 'requireQuadsFromConsecutiveLayers', cms.bool(False)).value()):
        setattr(process, PIXEL_TRACK_COUNT, cms.EDProducer('MkFitAlpakaPixelTrackCountProducer@alpaka',
                                                           pixelTracksSoA=dev.pixelTracksSoA,
                                                           minQuality=cms.string('tight')))
        process.hltMkFitAlpakaTask.add(getattr(process, PIXEL_TRACK_COUNT))
        dev.pixelTracks = cms.InputTag('')
        dev.pixelTrackCount = cms.InputTag(PIXEL_TRACK_COUNT)
    # read before LST: no scheduling on the mkFit seeds
    eoh.seeds = cms.InputTag('')
    seq = process.HLTInitialStepSequence
    seq.insert(seq.index(menuInput), dev)
    _onDemand(process, menuInput)
    _onDemand(process, seeds)
    process.hltLST.lstInput = LST_INPUT_DEVICE
    getattr(process, BUILD_DEVICE).pixelSeedStates = cms.InputTag(LST_INPUT_DEVICE, 'pixelSeedStates')


def _seedHandoff(process):
    """The mkFit seeds are made on the device from the LST track candidates and the pixel seed hit lists (they replace
    LSTOutputConverter + MkFitSeedConverter, no host copy of the candidates); the TrajectorySeed collection leaves the
    sequences (on demand only, not valid with the device LST input: doc/DEVIATIONS.txt)."""
    lstSeeds = getattr(process, LST_SEEDS)
    mkSeeds = getattr(process, MKFIT_SEEDS)
    if lstSeeds.type_() != 'LSTOutputConverter' or mkSeeds.type_() != 'MkFitSeedConverter':
        raise RuntimeError('customizeHLTforMkFitAlpaka: expected LSTOutputConverter / MkFitSeedConverter, found %s / %s'
                           % (lstSeeds.type_(), mkSeeds.type_()))
    if mkSeeds.seeds.getModuleLabel() != LST_SEEDS:
        raise RuntimeError('customizeHLTforMkFitAlpaka: %s reads %s' % (MKFIT_SEEDS, mkSeeds.seeds.getModuleLabel()))
    if lstSeeds.produceTrackCandidates.value():
        raise RuntimeError('customizeHLTforMkFitAlpaka: %s produces track candidates' % LST_SEEDS)
    # the hand-off makes the seeds of every candidate type, as these settings do
    if not (lstSeeds.includeT5s.value() and lstSeeds.includeNonpLSTSs.value() and lstSeeds.produceSeeds.value()):
        raise RuntimeError('customizeHLTforMkFitAlpaka: %s needs includeT5s, includeNonpLSTSs and produceSeeds'
                           % LST_SEEDS)
    build = getattr(process, BUILD_DEVICE)
    # the pixel seed hits: the CA seeds' creator option, all the hits of the device seed rows
    fourthHit = True if _deviceSeedRows(process) else _pixelSeedsUseAllHits(process)
    handoff = cms.EDProducer('MkFitAlpakaSeedHandoff@alpaka',
                             lstOutput=lstSeeds.lstOutput,
                             pixelSeedStates=build.pixelSeedStates,
                             eventOfHits=build.eventOfHits,
                             # no legacy pixel tracks: the count from pixelSeedStates, the pure-pLS creator refits by
                             # the build module's LST seed fit (fallback: pixelTracks = hltPhase2PixelTracks, with
                             # pixelHits = hltMkFitSiPixelHits for EventOfHits pixel rows in SoA order)
                             pixelTracks=cms.InputTag(''),
                             otClusters=cms.InputTag(OT_CLUSTERS),
                             Phase2StripCPE=getattr(process, OT_RECHITS).Phase2StripCPE,
                             includeFourthHit=cms.bool(fourthHit),
                             dropOTHitsPurePLS=lstSeeds.dropOTHitsPurePLS,
                             maxITHitsToDropOTHitsPurePLS=lstSeeds.maxITHitsToDropOTHitsPurePLS,
                             SeedCreatorPSet=lstSeeds.SeedCreatorPSet.clone())
    setattr(process, MKFIT_SEEDS, handoff)
    for name, value in _creatorSettings(process, lstSeeds.SeedCreatorPSet, LST_SEEDS).items():
        setattr(build, name, value)
    # the creator refits the pixel hits with the track angles (its TTRHBuilder): the device seed fit with the device
    # fit's PixelCPEGeneric, which must be the builder's pixel CPE
    creator = lstSeeds.SeedCreatorPSet
    if hasattr(creator, 'refToPSet_'):
        creator = getattr(process, creator.refToPSet_.value())
    builder = _esByComponentName(process, creator.TTRHBuilder.value(), 'TkTransientTrackingRecHitBuilder')
    _checkCpeConfig(process, builder.PixelCPE.value())
    build.seedFitCpe = cms.bool(True)
    build.cpeTables = getattr(process, FIT_DEVICE).cpeTables
    build.deviceSeeds = cms.InputTag(MKFIT_SEEDS)
    build.trajectorySeeds = cms.InputTag('')
    build.pixelTrackOfSeed = cms.InputTag(MKFIT_SEEDS, 'pixelTrackOfSeed')
    # the status counters of the LST input and the hand-off reach the build module's status check
    build.statusInputs = cms.VInputTag(cms.InputTag(LST_INPUT_DEVICE, 'status'), cms.InputTag(MKFIT_SEEDS, 'status'))
    conv = process.hltInitialStepTracks
    if conv.trajectoryInEvent.value():
        raise RuntimeError('customizeHLTforMkFitAlpaka: hltInitialStepTracks.trajectoryInEvent needs the '
                           'TrajectorySeed collection, which the device seed hand-off does not make')
    conv.seeds = cms.InputTag('')
    conv.seedCount = cms.InputTag(MKFIT_SEEDS, 'pixelTrackOfSeed')
    # the TrajectorySeed collection leaves the menu; validation readers of it make it on demand
    _onDemand(process, lstSeeds)


def _pcaDevice(process):
    """The converter's state at the beam-line PCA from the device (closed-form field volume); rows the device cannot
    do fall back to TSCBLBuilderNoMaterial on the host."""
    conv = process.hltInitialStepTracks
    setattr(process, OUTCONV_STATES, cms.EDProducer('MkFitAlpakaOutConvStateProducer@alpaka',
                                                    tracks=cms.InputTag(FIT_DEVICE), beamSpot=conv.beamSpot))
    process.hltMkFitAlpakaTask.add(getattr(process, OUTCONV_STATES))
    conv.pcaStates = cms.InputTag(OUTCONV_STATES)


def _legacyOTRecHitsOnDemand(process):
    """The legacy OT rechit producer leaves the sequences; no scheduled reader may remain except the SerialSync
    (validation) ones, for which it runs on demand."""
    legacy = getattr(process, OT_RECHITS)
    readers = sorted(set(where.split('.')[0] for where in _consumers(process, OT_RECHITS, skip=(OT_RECHITS,))))
    holders = list(process.sequences_().values()) + list(process.paths_().values()) + list(process.endpaths_().values())
    # moduleNames() includes the associated tasks: the modules in the device task (and the host-hit copies) run on
    # demand only
    onDemand = process.hltMkFitAlpakaTask.moduleNames()
    if hasattr(process, 'hltMkFitHostHitsTask'):
        onDemand |= process.hltMkFitHostHitsTask.moduleNames()
    production = [label for label in readers if not label.endswith(SERIAL) and label not in onDemand
                  and any(label in holder.moduleNames() for holder in holders)]
    if production:
        raise RuntimeError('customizeHLTforMkFitAlpaka: readers of %s left: %s' % (OT_RECHITS, production))
    _onDemand(process, legacy)


def _hostSeedPath(process):
    """Pixel seeds other than the CA's (e.g. the mkFit seeder's, phase2MkSeeder): the host LST input, LSTOutputConverter
    and MkFitSeedConverter stay (with the host hit converters and the legacy OT rechits); the device EventOfHits and OT
    rechits are made before the pixel seeds (their readers, e.g. the seeder, run before LST), the device states at the
    beam line as in the end-to-end chain."""
    eoh = getattr(process, EOH)
    eoh.seeds = cms.InputTag('')
    getattr(process, OT_DEVICE).seeds = cms.InputTag('')
    _pcaDevice(process)


def _endToEnd(process):
    """From the LST output to the fitted tracks on the device: OT rechits for the CA and LST, the device LST input,
    the seed hand-off with the device seed fit, the beam-line PCA on the device."""
    _otRecHitsForCAAndLST(process)
    _lstInputDevice(process)
    _seedHandoff(process)
    _pcaDevice(process)
    _legacyOTRecHitsOnDemand(process)


def _endToEndFromSeedRows(process):
    """_endToEnd for the generic device pixel seed rows: the device LST input from the rows, the seed hand-off with the
    device seed fit, the beam-line PCA on the device; the device OT rechits feed the CA OT layers if the CA runs."""
    if hasattr(process, CA_OT) and _inSequenceOrTask(process, CA_OT):
        _otRecHitsForCAAndLST(process)
    else:
        # read before LST (the LST input): no scheduling on the mkFit seeds
        getattr(process, OT_DEVICE).seeds = cms.InputTag('')
        _otHitsOnDemand(process)
    _lstInputDeviceFromSeeds(process)
    _seedHandoff(process)
    _pcaDevice(process)
    _legacyOTRecHitsOnDemand(process)


def customizeHLTforMkFitAlpaka(process):
    """The mkFit chain of the LST initial step on the device (needs the mkFit final fit: not with trackingCKFFit)."""
    if hasattr(process, BUILD_DEVICE):  # applied already
        return process
    if not hasattr(process, BUILD):
        raise RuntimeError('customizeHLTforMkFitAlpaka: no %s in the process: trackingMkFitAlpaka needs the HLT menu '
                           'with the mkFit initial step' % BUILD)
    _keepHostHits(process)
    caSeeds = _caPixelSeeds(process)
    deviceRows = _deviceSeedRows(process)
    pixelCPE = _deviceFit(process)
    _deviceHits(process, keepHostConverters=not (caSeeds or deviceRows))
    _outputConversion(process, pixelCPE)
    if caSeeds or deviceRows:
        _pixelIndexFromEventOfHits(process)
    _earlyDelete(process)
    _serialSyncClones(process)
    if caSeeds:
        _endToEnd(process)
    elif deviceRows:
        _endToEndFromSeedRows(process)
    else:
        _hostSeedPath(process)
    _checkEarlyDeleteReaders(process)
    return process

