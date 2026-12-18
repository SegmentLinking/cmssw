# Phase-2 HLT: the mkFit chain of the LST initial step on the device (procModifiers trackingMkFitFit,trackingMkFitAlpaka
# or this customisation on top of trackingMkFitFit); the menu's module labels are kept, so downstream InputTags resolve.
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
# non-default value refuses the swap
_FIT_HONOURED = {'tracks', 'eventOfHits', 'mkFitPixelHits', 'pixelCPE', 'candCutSel', 'candMinPtCut',
                 'candMinNHitsCut', 'candMinPtRelaxedCut', 'candMinAbsEtaForRelaxedCut', 'mkFitSilent',
                 'limitConcurrency', 'mightGet'}
# MkFitProducer building routines the device implements (MkFinderV2p2); its tunings come with the iteration config, so
# the device module needs only the name
_BUILDING_ROUTINES = ('v2p2',)
# plugins that read the hit labels only as MkFitClusterIndexToHit
_INDEX_ONLY_READERS = ('MkFitOutputConverter', 'MkFitOutputTrackConverter', 'MkFitAlpakaBuildProducer@alpaka',
                       'MkFitAlpakaFitDeviceProducer@alpaka')
# device products deleted early (RecoTracker/Configuration customiseEarlyDeleteForMkFit): label -> the readers allowed
_EARLY_DELETE_READERS = {EOH: (BUILD_DEVICE, FIT_DEVICE), OT_DEVICE: (EOH,),
                         BUILD_DEVICE: (FIT_DEVICE, BUILD + 'StatusCheck')}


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


def _checkCpeConfig(process, fitModule):
    """The menu fit's CPE is the PixelCPEGeneric the device code implements, and the PixelCPEFastParams producer (the
    module constants of the device tables) has the same Lorentz settings. The C++ side cross-checks the tables per
    IOV."""
    gen = _esByComponentName(process, fitModule.pixelCPE.value(), 'PixelCPEGeneric')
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
                                                  pixelHits=cms.InputTag(menuBuild.pixelHits.value()),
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
    # the menus define the fit module either way; trackingMkFitFit makes hltInitialStepTracks convert its output
    tracks = getattr(process, 'hltInitialStepTracks', None)
    if not hasattr(process, FIT) or tracks is None or not hasattr(tracks, 'src') or \
            tracks.src.getModuleLabel() != FIT:
        raise RuntimeError('customizeHLTforMkFitAlpaka: hltInitialStepTracks does not convert %s (procModifier '
                           'trackingMkFitFit needed)' % FIT)
    menu = getattr(process, FIT)
    if menu.type_() != 'MkFitFitProducer':
        raise RuntimeError('customizeHLTforMkFitAlpaka: expected MkFitFitProducer as %s, found %s'
                           % (FIT, menu.type_()))
    _checkMkFitFitConfig(menu)
    fast = _checkCpeConfig(process, menu)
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
                         eventOfHits=cms.InputTag(EOH), pixelHits=cms.InputTag(menu.mkFitPixelHits.getModuleLabel()),
                         esData=cms.ESInputTag('', ES_LABEL), candCutSel=menu.candCutSel,
                         candMinPtCut=menu.candMinPtCut, candMinNHitsCut=menu.candMinNHitsCut,
                         candMinPtRelaxedCut=menu.candMinPtRelaxedCut,
                         candMinAbsEtaForRelaxedCut=menu.candMinAbsEtaForRelaxedCut, cpe=cms.bool(True),
                         storeHitStates=cms.bool(getattr(menu, 'storeHitStates', cms.bool(False)).value()),
                         cpeTables=cms.string(CPE_ES_LABEL), pixelClusters=clusters,
                         pixelClustersSoA=cms.InputTag(clusterModule.src.getModuleLabel()))
    setattr(process, FIT_DEVICE, dev)
    process.hltMkFitAlpakaTask.add(dev)
    delattr(process, FIT)
    return menu.pixelCPE.value()


def _deviceHits(process):
    """Device hit input: the EventOfHits builds its hits from the pixel rechit SoA and the device OT rechits (made from
    the OT clusters); the RecoTracker/MkFit OT hit converter is replaced by an index-only map of the legacy OT rechits
    under the same label (the pixel map comes from the EventOfHits, _pixelIndexFromEventOfHits)."""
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
    setattr(process, OT_HITS, cms.EDProducer('MkFitAlpakaPhase2ClusterIndexToHit', hits=cms.InputTag(OT_RECHITS)))
    bad = ['%s (%s)' % (where, getattr(process, where.split('.')[0]).type_())
           for hits in (PIX_HITS, OT_HITS) for where in _consumers(process, hits)
           if getattr(process, where.split('.')[0]).type_() not in _INDEX_ONLY_READERS
           and _inSequenceOrTask(process, where.split('.')[0])]
    if bad:
        raise RuntimeError('customizeHLTforMkFitAlpaka: modules that need the host MkFitHitWrapper read %s/%s: %s'
                           % (PIX_HITS, OT_HITS, bad))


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
    """The pixel MkFitClusterIndexToHit comes from the EventOfHits (filled in its pass over the legacy pixel rechits);
    the menu pixel hit converter leaves the menu."""
    eoh = getattr(process, EOH)
    pix = getattr(process, PIX_HITS)
    if eoh.pixelRecHits.getModuleLabel() != pix.hits.getModuleLabel():
        raise RuntimeError('customizeHLTforMkFitAlpaka: %s reads %s, %s reads %s'
                           % (EOH, eoh.pixelRecHits.getModuleLabel(), PIX_HITS, pix.hits.getModuleLabel()))
    eoh.producePixelIndexToHit = cms.bool(True)
    _retag(process, PIX_HITS, cms.InputTag(EOH, 'pixelIndexToHit'), skip=(PIX_HITS,))
    left = _consumers(process, PIX_HITS, skip=(PIX_HITS,))
    if left:
        raise RuntimeError('customizeHLTforMkFitAlpaka: readers of %s left: %s' % (PIX_HITS, left))
    delattr(process, PIX_HITS)


def _earlyDelete(process):
    """The device EventOfHits, OT rechit SoA and building TrackSoA are deleted early (customiseEarlyDeleteForMkFit).
    Their last readers (the fit, the EventOfHits) make the allocation queue (the producer's 'queue' product) wait for
    their reads."""
    getattr(process, FIT_DEVICE).eventOfHitsQueue = cms.InputTag(EOH, 'queue')
    getattr(process, FIT_DEVICE).tracksQueue = cms.InputTag(BUILD_DEVICE, 'queue')
    getattr(process, EOH).otSoAQueue = cms.InputTag(OT_DEVICE, 'queue')
    # made on demand once the seeds exist (unscheduled), as is the OT SoA it reads: both then live only while mkFit runs
    eoh = getattr(process, EOH)
    eoh.seeds = getattr(process, BUILD_DEVICE).seeds
    getattr(process, OT_DEVICE).seeds = eoh.seeds
    _removeFromDirectSequences(process, eoh)
    process.hltMkFitAlpakaTask.add(eoh)
    for label, readers in _EARLY_DELETE_READERS.items():
        tags = {}
        for reader, module in _modules(process):
            _visitTags(module, reader + '.', lambda pset, name, index, tagLabel, where: tags.update(
                {where: (getattr(pset, name) if index is None else getattr(pset, name)[index])})
                if tagLabel == label else None)
        others = [where for where, tag in tags.items() if where.split('.')[0] not in readers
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


def customizeHLTforMkFitAlpaka(process):
    """The mkFit chain of the LST initial step on the device (needs --procModifiers trackingMkFitFit)."""
    if hasattr(process, BUILD_DEVICE):  # applied already
        return process
    if not hasattr(process, BUILD):
        raise RuntimeError('customizeHLTforMkFitAlpaka: no %s in the process: trackingMkFitAlpaka needs the HLT menu '
                           'with the mkFit initial step' % BUILD)
    _keepHostHits(process)
    pixelCPE = _deviceFit(process)
    _deviceHits(process)
    _outputConversion(process, pixelCPE)
    _pixelIndexFromEventOfHits(process)
    _earlyDelete(process)
    _serialSyncClones(process)
    return process

