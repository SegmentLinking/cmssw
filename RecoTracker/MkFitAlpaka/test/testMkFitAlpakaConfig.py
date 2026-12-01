#!/usr/bin/env python3
# The configurations with the procModifiers trackingMkFitFit,trackingMkFitAlpaka compared with the same ones with
# trackingMkFitFit alone, for the HLT_75e33 menus with other procModifiers and for the offline LST step: only the mkFit
# modules change, the modules find their inputs, and the parameters in common with the host module are the same. Where the
# seeds are also made in Alpaka (trackingMkFitAlpakaDeviceSeeds) the host settings must be the ones that these modules
# implement. Each configuration is made in its own interpreter, since the modifiers of a process cannot change once it is
# loaded.
import importlib
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HOST, ALPAKA = 'trackingMkFitFit', 'trackingMkFitAlpaka'
OFFLINE = 'Configuration.StandardSequences.Reconstruction_cff'
OFFLINE_MODIFIERS = ('trackingLST', 'seedingLST', 'trackingMkFitHighPtTripletStep')
MENU = 'HLTrigger.Configuration.HLT_75e33_cff'
CONFIGURATIONS = [(MENU, ()), (MENU, ('alpakaValidationHLT',)), (MENU, ('mtd_at_hlt',)),
                  (MENU, ('alpakaValidationHLT', 'mtd_at_hlt')), (MENU, ('phase2MuonPixelTracksSelector',)),
                  (MENU, ('phase2MuonSeedsSelector',)), (MENU, ('phase2CAVectorHits',)),
                  (MENU, ('trackingLST',)), (MENU, ('trackingLST', 'alpakaValidationHLT')),
                  (MENU, ('ngtScouting',)), (MENU, ('ngtScouting', 'alpakaValidationHLT')),
                  (MENU, ('ngtScouting', 'trackingLST')), (MENU, ('ngtScouting', 'trackingLST', 'alpakaValidationHLT')),
                  ('HLTrigger.Configuration.HLT_75e33_timing_cff', ()),
                  ('HLTrigger.Configuration.HLT_75e33_trackingOnly_cff', ()),
                  ('HLTrigger.Configuration.HLT_NGTScouting_cff', ('ngtScouting',)),
                  ('HLTrigger.Configuration.HLT_NGTScouting_cff', ('ngtScouting', 'trackingLST')),
                  (OFFLINE, OFFLINE_MODIFIERS), (OFFLINE, OFFLINE_MODIFIERS + ('alpakaValidationLST',))]
# the menus with the host seeds
HOST_SEEDS = {'mtd_at_hlt', 'ngtScouting', 'phase2CAVectorHits', 'phase2MuonSeedsSelector'}

# module in Alpaka -> the host module it stands for
HLT_CHAIN = {'hltMkFitAlpakaOTRecHits': 'hltMkFitSiPhase2Hits',
             'hltMkFitAlpakaPhase2ClusterIndexToHit': 'hltMkFitSiPhase2Hits',
             'hltMkFitAlpakaEventOfHits': 'hltMkFitEventOfHits',
             'hltInitialStepTrackCandidatesMkFitDevice': 'hltInitialStepTrackCandidatesMkFit',
             'hltInitialStepTrackCandidatesMkFitFitDevice': 'hltInitialStepTrackCandidatesMkFitFit',
             'hltInitialStepTracks': 'hltInitialStepTracks'}
DEVICE_SEEDS_CHAIN = dict(HLT_CHAIN, **{'hltInputLSTDevice': 'hltInputLST',
                                        'hltInitialStepMkFitSeedsDevice': 'hltInitialStepTrajectorySeedsLST',
                                        'hltInitialStepOutConvStates': None})
OFFLINE_CHAIN = {'mkFitAlpakaOTRecHits': 'mkFitSiPhase2Hits',
                 'mkFitAlpakaEventOfHits': 'mkFitEventOfHits',
                 'highPtTripletStepTrackCandidatesMkFitDevice': 'highPtTripletStepTrackCandidatesMkFit',
                 'highPtTripletStepTrackCandidatesMkFitFitDevice': 'highPtTripletStepTrackCandidatesMkFitFit',
                 'highPtTripletStepTracks': 'highPtTripletStepTracks'}
# the host modules the menu then does not need, unless another step reads them (the muon mkFit step)
HLT_REPLACED = {'hltMkFitSiPixelHits', 'hltMkFitSiPhase2Hits', 'hltMkFitEventOfHits',
                'hltInitialStepTrackCandidatesMkFit', 'hltInitialStepTrackCandidatesMkFitFit'}
# inputs of the monitoring and of the offline step that come from elsewhere
RAW_INPUTS = {'offlineBeamSpot', 'onlineMetaDataDigis', 'scalersRawToDigi', 'gtStage2Digis'}
# with the seeds in Alpaka no menu needs these, only the validation still makes the legacy OT rechits
DEVICE_SEEDS_REPLACED = {'hltPhase2OtRecHitsSoA', 'hltInitialStepSeeds', 'hltInputLST', 'hltInitialStepMkFitSeeds',
                         'hltInitialStepTrajectorySeedsLST', 'hltInitialStepTrajectorySeedsLSTTracks',
                         'hltInitialStepTrajectorySeedsLSTTracksSerialSync',
                         'hltInitialStepSeedsTrackToTrackSerialSync'}
OT_RECHITS = 'hltSiPhase2RecHits'
# and these modules, with their SerialSync copies, read the chain
DEVICE_SEEDS_CHANGED = {'hltLST': {'lstInput'}, 'hltPhase2PixelTracksSoA': {'trackerRecHitsSoA'},
                        'hltPhase2PixelTracks': {'outerTrackerRecHitSrc', 'outerTrackerRecHitSoAConverterSrc',
                                                 'otClustersOnDemand', 'Phase2StripCPE'},
                        'hltInputLSTSerialSync': {'pixelSeeds'}}
# the products for the pixel tracks and for the LST input, which the SerialSync copies do not make
SERIAL_CHANGED = {'produceCAHits', 'producePixelSrcRows'}
# the parameters that name the inputs, which differ by construction
INPUTS = {'eventOfHits', 'pixelHits', 'mkFitPixelHits', 'mkFitStripHits', 'tracks', 'hits'}
# products deleted early on the device (customiseEarlyDeleteForMkFit): type -> parameters of the readers that make the
# queue of the product wait for them, or that read a host product of the module only
EARLY_DELETED = {'MkFitAlpakaOTRecHitsProducer': {'otSoA'},
                 'MkFitAlpakaEventOfHitsProducer': {'eventOfHits', 'pixelHits', 'mkFitPixelHits'},
                 'MkFitAlpakaBuildProducer': {'eventOfHits', 'tracks', 'status'}}
# the PixelCPEGeneric settings the final fit in Alpaka implements (interface/fit/CpeGeneric.h)
CPE_SETTINGS = {'UseErrorsFromTemplates': True, 'TruncatePixelCharge': False, 'IrradiationBiasCorrection': False,
                'DoCosmics': False, 'inflate_errors': False, 'eff_charge_cut_lowX': 0., 'eff_charge_cut_lowY': 0.,
                'eff_charge_cut_highX': 1., 'eff_charge_cut_highY': 1., 'size_cutX': 3., 'size_cutY': 3.,
                'EdgeClusterErrorX': 50., 'EdgeClusterErrorY': 85., 'useLAWidthFromDB': True,
                'LoadTemplatesFromDB': True}
# the module constants of the device come from PixelCPEFastParams, which must have the same Lorentz-angle settings
CPE_LORENTZ = {'useLAFromDB': True, 'lAOffset': 0., 'lAWidthBPix': 0., 'lAWidthFPix': 0., 'doLorentzFromAlignment': False,
               'useLAWidthFromDB': True, 'Alpha2Order': True}
# the host settings that the LST input and the seeds in Alpaka implement: the seeds of all pixel tracks from all their
# hits, and the ones of every type of LST track candidate
SEED_SETTINGS = {'hltPhase2PixelTracks': {'useOTExtension': True, 'minQuality': 'tight'},
                 'hltInitialStepSeeds': {'InputCollection': 'hltPhase2PixelTracks', 'InputVertexCollection': '',
                                         'usePV': False, 'useEventsWithNoVertex': True, 'produceComplement': False,
                                         'useProtoTrackKinematics': False, 'removeOTRechits': True},
                 'hltInitialStepTrajectorySeedsLST': {'includeT5s': True, 'includeNonpLSTSs': True,
                                                      'produceSeeds': True, 'produceTrackCandidates': False}}
CREATOR_SETTINGS = {'ComponentName': 'SeedFromConsecutiveHitsCreator', 'forceKinematicWithRegionDirection': False,
                    'magneticField': ''}
PROPAGATOR_SETTINGS = {'PropagationDirection': 'alongMomentum', 'SimpleMagneticField': '', 'useRungeKutta': False}


def describe(target, modifiers):
    """The modules of a configuration, with their parameters and the scheduled ones, as JSON."""
    import FWCore.ParameterSet.Config as cms
    from Configuration.Eras.Era_Phase2C22I13M9_cff import Phase2C22I13M9
    process = cms.Process('TEST', Phase2C22I13M9,
                          *[getattr(importlib.import_module('Configuration.ProcessModifiers.%s_cff' % name), name)
                            for name in modifiers])
    process.load(target)
    if target == OFFLINE:
        scheduled = process.HighPtTripletStepTask.moduleNames() | process.HighPtTripletStepTaskSerialSync.moduleNames()
    else:
        scheduled = set().union(*[path.moduleNames() for path in process.schedule])

    def value(parameter):
        if isinstance(parameter, (cms.PSet, cms.VPSet)):
            return parameter.dumpPython()
        if isinstance(parameter, cms.InputTag):
            return parameter.value().replace('"', '')
        value = parameter.value() if hasattr(parameter, 'value') else parameter
        return value if isinstance(value, (bool, int, float, str)) else str(value)

    def parameters(pset):
        return {name: value(getattr(pset, name)) for name in pset.parameterNames_()}

    def tags(module):
        found = {}
        for name in module.parameterNames_():
            parameter = getattr(module, name)
            for tag in parameter if isinstance(parameter, cms.VInputTag) else [parameter]:
                if isinstance(parameter, (cms.InputTag, cms.VInputTag)):
                    tag = tag if isinstance(tag, cms.InputTag) else cms.InputTag(tag)
                    found.setdefault(name, []).append((tag.getModuleLabel(), tag.getProductInstanceLabel()))
        return found

    def creator(module):
        pset = getattr(module, 'SeedCreatorPSet', cms.PSet())
        return parameters(getattr(process, pset.refToPSet_.value()) if hasattr(pset, 'refToPSet_') else pset)

    def content(modules):
        return {label: {'type': module.type_(), 'tags': tags(module), 'creator': creator(module),
                        'parameters': parameters(module)}
                for label, module in modules.items()}

    modules = dict(process.producers_(), **process.filters_())
    modules.update(process.analyzers_())
    # the tasks also name event setup producers
    return {'scheduled': sorted(scheduled & modules.keys()), 'modules': content(modules), 'es': content(process.es_producers_())}


def notMade(configuration):
    """The inputs that name an initial-step or mkFit module of a menu which is not scheduled."""
    modules, scheduled = configuration['modules'], set(configuration['scheduled'])
    return {'%s.%s reads %s, which is not scheduled' % (label, name, source) for label in scheduled
            for name, tags in modules[label]['tags'].items() for source, _ in tags
            if source in modules and source not in scheduled and re.search('InitialStep|[mM]kFit', source)}


def compareSeeds(host, alpaka):
    """What the LST input and the seeds in Alpaka do not implement of the host modules they stand for."""
    modules, hostModules = alpaka['modules'], host['modules']
    products = {es['parameters'].get('ComponentName'): es['parameters'] for es in host['es'].values()}
    wrong = ['%s.%s is not %s, as the seeds in Alpaka need' % (label, name, supported)
             for label, settings in SEED_SETTINGS.items() for name, supported in settings.items()
             if hostModules[label]['parameters'][name] != supported]
    if hostModules['hltInputLST']['tags']['pixelSeeds'] != [['hltInitialStepSeeds', '']]:
        wrong.append('hltInputLST does not read hltInitialStepSeeds only')
    # the device fits emulate these seed creators, the one of the LST seeds with the pixel CPE of the final fit
    for label, original in (('hltInputLSTDevice', 'hltInitialStepSeeds'),
                            ('hltInitialStepTrackCandidatesMkFitDevice', 'hltInitialStepTrajectorySeedsLST')):
        creator, fit = hostModules[original]['creator'], modules[label]['parameters']
        propagator = products[creator['propagator']]
        for settings, supported in ((creator, CREATOR_SETTINGS), (propagator, PROPAGATOR_SETTINGS)):
            wrong += ['%s of %s = %s, the seeds in Alpaka need %s' % (name, original, settings[name], needed)
                      for name, needed in supported.items() if settings[name] != needed]
        if propagator['ptMin'] > 0:
            wrong.append('ptMin of %s = %s' % (original, propagator['ptMin']))
        for name, theirs in (('seedCreatorMinOneOverPtError', creator['MinOneOverPtError']),
                             ('seedCreatorOriginTransverseErrorMultiplier', creator['OriginTransverseErrorMultiplier']),
                             ('seedPropagatorMaxDPhi', propagator['MaxDPhi'])):
            if fit[name] != theirs:
                wrong.append('%s.%s = %s, %s has %s' % (label, name, fit[name], original, theirs))
    cpe = products[hostModules['hltInitialStepTrajectorySeedsLST']['creator']['TTRHBuilder']]['PixelCPE']
    if cpe != hostModules['hltInitialStepTrackCandidatesMkFitFit']['parameters']['pixelCPE']:
        wrong.append('the LST seeds have the pixel CPE %s, not the one of the final fit' % cpe)
    # the converter refuses Trajectories without TrajectorySeeds
    tracks = modules['hltInitialStepTracks']['parameters']
    if tracks['trajectoryInEvent'] and not tracks['seeds']:
        wrong.append('hltInitialStepTracks.trajectoryInEvent without TrajectorySeeds')
    # the legacy OT rechits are for the validation
    wrong += ['%s reads %s' % (label, OT_RECHITS) for label in alpaka['scheduled'] if not label.endswith('SerialSync')
              and any(source == OT_RECHITS for tags in modules[label]['tags'].values() for source, _ in tags)]
    return wrong


def compare(target, modifiers, host, alpaka, neither):
    """What is wrong with the configuration in Alpaka, given the ones with the host modules and without modifier."""
    wrong = [] if target == OFFLINE else sorted((notMade(host) | notMade(alpaka)) - notMade(neither))
    deviceSeeds = target != OFFLINE and not HOST_SEEDS & set(modifiers)
    chain = OFFLINE_CHAIN if target == OFFLINE else DEVICE_SEEDS_CHAIN if deviceSeeds else HLT_CHAIN
    replaced = {original for original in chain.values()} if target == OFFLINE else HLT_REPLACED
    inputs, changed = INPUTS, {}
    if deviceSeeds:
        replaced = replaced | DEVICE_SEEDS_REPLACED | {OT_RECHITS}
        inputs, changed = INPUTS | {'seeds'}, DEVICE_SEEDS_CHANGED
    modules, hostModules = alpaka['modules'], host['modules']
    scheduled, hostScheduled = set(alpaka['scheduled']), set(host['scheduled'])
    serial = {label + 'SerialSync' for label in list(chain) + ['hltInitialStepMkFitSeeds']}
    serial.add('hltInitialStepTracksTrackToTrackSerialSync')
    if 'hltInitialStepTrackCandidatesMkFitFit' not in hostScheduled and target != OFFLINE:
        # a menu without the mkFit initial step does not change
        return wrong + ['%s scheduled without the mkFit initial step' % label
                        for label in sorted(scheduled ^ hostScheduled)]
    missing = [label for label in chain if label not in scheduled]
    if missing:
        return wrong + ['not scheduled: %s' % missing]
    others = scheduled - hostScheduled - set(chain) - serial
    if others:
        wrong.append('new modules besides the chain: %s' % sorted(others))
    gone = hostScheduled - scheduled
    if gone - replaced:
        wrong.append('modules gone: %s' % sorted(gone - replaced))
    if deviceSeeds:
        wrong += ['%s is still scheduled' % label for label in sorted(scheduled & DEVICE_SEEDS_REPLACED)]
        wrong += compareSeeds(host, alpaka)
    for label in sorted((scheduled & hostScheduled) - set(chain)):
        mine, theirs = modules[label]['parameters'], hostModules[label]['parameters']
        differ = {name for name in set(mine) | set(theirs) if mine.get(name) != theirs.get(name)}
        if modules[label]['type'] != hostModules[label]['type'] or \
                differ - changed.get(label, changed.get(label.removesuffix('SerialSync'), set())):
            wrong.append('%s changes: %s' % (label, sorted(differ)))
        wrong += ['%s.%s reads %s, which is gone' % (label, name, source)
                  for name, tags in modules[label]['tags'].items() for source, _ in tags if source in gone]
    wrong += ['event setup producer %s changes' % label for label, producer in sorted(host['es'].items())
              if alpaka['es'].get(label) != producer]
    # inputs: made by a scheduled module (offline: by a module of the process, the step is one task of many)
    known = modules if target == OFFLINE else scheduled
    wrong += ['%s.%s reads %s, which is not scheduled' % (label, name, source)
              for label in sorted(scheduled & (set(chain) | serial)) for name, tags in modules[label]['tags'].items()
              for source, _ in tags if source and source not in known and source not in RAW_INPUTS]
    # parameters in common with the host module, for the SerialSync copies those of the module they copy
    for label, original in chain.items():
        if original is None or original not in hostModules:
            continue
        mine, theirs = modules[label]['parameters'], hostModules[original]['parameters']
        for name in sorted(set(mine) & set(theirs) - inputs):
            if mine[name] != theirs[name]:
                wrong.append('%s.%s = %s, %s has %s' % (label, name, mine[name], original, theirs[name]))
    for label in sorted(scheduled & serial):
        copied = label.removesuffix('SerialSync')
        if copied not in chain:
            continue
        mine, theirs = modules[label]['parameters'], modules[copied]['parameters']
        for name in sorted(set(mine) & set(theirs) - set(modules[copied]['tags']) - SERIAL_CHANGED):
            if mine[name] != theirs[name]:
                wrong.append('%s.%s = %s, %s has %s' % (label, name, mine[name], copied, theirs[name]))
        kind = modules[label]['type'].removeprefix('alpaka_serial_sync::')
        if kind not in (modules[copied]['type'].removesuffix('@alpaka'), hostModules[chain[copied]]['type']):
            wrong.append('%s has type %s' % (label, modules[label]['type']))
    # readers of the products that are deleted early
    for label in scheduled:
        for name, tags in modules[label]['tags'].items():
            for source, instance in tags:
                kind = modules[source]['type'].removeprefix('alpaka_serial_sync::').removesuffix('@alpaka') \
                    if source in modules else ''
                if kind in EARLY_DELETED and not instance and name not in EARLY_DELETED[kind]:
                    wrong.append('%s.%s reads %s, which is deleted early' % (label, name, source))
    # the iteration config of the ES products and the pixel CPE of the final fit
    build = next(label for label in chain if label.endswith('MkFitDevice'))
    fit = next(label for label in chain if label.endswith('MkFitFitDevice'))
    products = {es['parameters'].get('ComponentName'): es for es in alpaka['es'].values()}
    for label, name in ((build, 'esData'), (fit, 'esData')):
        product = products.get(modules[label]['parameters'][name].removeprefix(':'))
        config = hostModules[chain[label]]['parameters']['config']
        if product is None or product['parameters']['iterationConfig'] != config:
            wrong.append('%s.%s is not made from %s' % (label, name, config))
    cpe = hostModules[chain[fit]]['parameters']['pixelCPE']
    generic, tables = products.get(cpe), products.get(modules[fit]['parameters']['cpeTables'])
    fast = products.get(tables['parameters']['cpeFastParams']) if tables else None
    if generic is None or fast is None:
        return wrong + ['no %s or no CPE tables of %s' % (cpe, fit)]
    wrong += ['%s.%s = %s, the final fit in Alpaka has %s' % (cpe, name, generic['parameters'][name], supported)
              for name, supported in CPE_SETTINGS.items() if generic['parameters'].get(name, supported) != supported]
    wrong += ['%s differs between %s and the CPE tables of %s' % (name, cpe, fit) for name, default in CPE_LORENTZ.items()
              if generic['parameters'].get(name, default) != fast['parameters'].get(name, default)]
    # the hits of the tracks: the host conversion takes the CPEs of its hit builder
    tracks = next(label for label in chain if label.endswith('Tracks'))
    builder = products[hostModules[tracks]['parameters']['ttrhBuilder'].removeprefix(':')]['parameters']
    if builder['PixelCPE'] != cpe:
        wrong.append('%s converts the hits with %s, the final fit uses %s' % (tracks, builder['PixelCPE'], cpe))
    if target != OFFLINE:
        # row k of a module in the pixel rechit SoA is rechit k of the legacy collection only for a copy of that SoA
        eventOfHits = modules['hltMkFitAlpakaEventOfHits']['tags']
        legacy, soa = eventOfHits['pixelRecHits'][0][0], eventOfHits['pixelSoA']
        if modules[legacy]['tags'].get('pixelRecHitSrc') != soa:
            wrong.append('%s is not made from %s' % (legacy, soa[0][0]))
    return wrong


def configuration(target, modifiers):
    result = subprocess.run([sys.executable, __file__, target, *modifiers], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError('%s with %s: %s' % (target, modifiers, result.stderr[-2000:]))
    return json.loads(result.stdout[result.stdout.index('{"scheduled"'):])


if len(sys.argv) > 1:
    print(json.dumps(describe(sys.argv[1], sys.argv[2:])))
    sys.exit(0)
failures = 0
with ThreadPoolExecutor(4) as pool:
    jobs = [(target, modifiers, [pool.submit(configuration, target, modifiers + own)
                                for own in ((HOST,), (HOST, ALPAKA), ())])
            for target, modifiers in CONFIGURATIONS]
    for target, modifiers, results in jobs:
        wrong = compare(target, modifiers, *[result.result() for result in results])
        failures += bool(wrong)
        print('%s %s %s' % ('FAIL' if wrong else 'ok  ', target.split('.')[-1], ','.join(modifiers)))
        for what in wrong:
            print('       ' + what)
sys.exit(1 if failures else 0)
