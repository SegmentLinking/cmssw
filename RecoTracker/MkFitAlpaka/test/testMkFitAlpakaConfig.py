#!/usr/bin/env python3
# The configurations with the procModifiers trackingMkFitFit,trackingMkFitAlpaka compared with the same ones with
# trackingMkFitFit alone, for the HLT_75e33 menus with other procModifiers and for the offline LST step: only the mkFit
# modules change, the modules find their inputs, and the parameters in common with the host module are the same. Each
# configuration is made in its own interpreter, since the modifiers of a process cannot change once it is loaded.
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
                  (MENU, ('alpakaValidationHLT', 'mtd_at_hlt')), (MENU, ('phase2MuonSeedsSelector',)),
                  (MENU, ('trackingLST',)), (MENU, ('trackingLST', 'alpakaValidationHLT')),
                  (MENU, ('ngtScouting',)), (MENU, ('ngtScouting', 'alpakaValidationHLT')),
                  (MENU, ('ngtScouting', 'trackingLST')), (MENU, ('ngtScouting', 'trackingLST', 'alpakaValidationHLT')),
                  ('HLTrigger.Configuration.HLT_75e33_timing_cff', ()),
                  ('HLTrigger.Configuration.HLT_75e33_trackingOnly_cff', ()),
                  ('HLTrigger.Configuration.HLT_NGTScouting_cff', ('ngtScouting',)),
                  ('HLTrigger.Configuration.HLT_NGTScouting_cff', ('ngtScouting', 'trackingLST')),
                  (OFFLINE, OFFLINE_MODIFIERS), (OFFLINE, OFFLINE_MODIFIERS + ('alpakaValidationLST',))]

# module in Alpaka -> the host module it stands for
HLT_CHAIN = {'hltMkFitAlpakaOTRecHits': 'hltMkFitSiPhase2Hits',
             'hltMkFitAlpakaPhase2ClusterIndexToHit': 'hltMkFitSiPhase2Hits',
             'hltMkFitAlpakaEventOfHits': 'hltMkFitEventOfHits',
             'hltInitialStepTrackCandidatesMkFitDevice': 'hltInitialStepTrackCandidatesMkFit',
             'hltInitialStepTrackCandidatesMkFitFitDevice': 'hltInitialStepTrackCandidatesMkFitFit',
             'hltInitialStepTracks': 'hltInitialStepTracks'}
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
        value = parameter.value() if hasattr(parameter, 'value') else parameter
        return value if isinstance(value, (bool, int, float, str)) else str(value)

    def labels(parameter):
        if isinstance(parameter, cms.InputTag):
            return [parameter.getModuleLabel()]
        if not isinstance(parameter, cms.VInputTag):
            return []
        return [(cms.InputTag(tag) if isinstance(tag, str) else tag).getModuleLabel() for tag in parameter]

    def content(modules):
        return {label: {'type': module.type_(),
                        'tags': {name: labels(getattr(module, name)) for name in module.parameterNames_()
                                 if labels(getattr(module, name))},
                        'parameters': {name: value(getattr(module, name)) for name in module.parameterNames_()}}
                for label, module in modules.items()}

    modules = dict(process.producers_(), **process.filters_())
    modules.update(process.analyzers_())
    # the tasks also name event setup producers
    return {'scheduled': sorted(scheduled & modules.keys()), 'modules': content(modules), 'es': content(process.es_producers_())}


def notMade(configuration):
    """The inputs that name an initial-step or mkFit module of a menu which is not scheduled."""
    modules, scheduled = configuration['modules'], set(configuration['scheduled'])
    return {'%s.%s reads %s, which is not scheduled' % (label, name, source) for label in scheduled
            for name, sources in modules[label]['tags'].items() for source in sources
            if source in modules and source not in scheduled and re.search('InitialStep|[mM]kFit', source)}


def compare(target, host, alpaka, neither):
    """What is wrong with the configuration in Alpaka, given the ones with the host modules and without modifier."""
    wrong = [] if target == OFFLINE else sorted((notMade(host) | notMade(alpaka)) - notMade(neither))
    chain = OFFLINE_CHAIN if target == OFFLINE else HLT_CHAIN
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
    gone = hostScheduled - scheduled - (HLT_REPLACED if target != OFFLINE else {chain_ for chain_ in chain.values()})
    if gone:
        wrong.append('modules gone: %s' % sorted(gone))
    for label in sorted((scheduled & hostScheduled) - set(chain)):
        if modules[label] != hostModules[label]:
            wrong.append('%s changes' % label)
    wrong += ['event setup producer %s changes' % label for label, producer in sorted(host['es'].items())
              if alpaka['es'].get(label) != producer]
    # inputs: made by a scheduled module (offline: by a module of the process, the step is one task of many)
    known = modules if target == OFFLINE else scheduled
    wrong += ['%s.%s reads %s, which is not scheduled' % (label, name, source)
              for label in sorted(scheduled & (set(chain) | serial)) for name, sources in modules[label]['tags'].items()
              for source in sources if source and source not in known and source not in RAW_INPUTS]
    # parameters in common with the host module, for the SerialSync copies those of the module they copy
    for label, original in chain.items():
        if original is None or original not in hostModules:
            continue
        mine, theirs = modules[label]['parameters'], hostModules[original]['parameters']
        for name in sorted(set(mine) & set(theirs) - INPUTS):
            if mine[name] != theirs[name]:
                wrong.append('%s.%s = %s, %s has %s' % (label, name, mine[name], original, theirs[name]))
    for label in sorted(scheduled & serial):
        copied = label.removesuffix('SerialSync')
        if copied not in chain:
            continue
        mine, theirs = modules[label]['parameters'], modules[copied]['parameters']
        for name in sorted(set(mine) & set(theirs) - set(modules[label]['tags'])):
            if mine[name] != theirs[name]:
                wrong.append('%s.%s = %s, %s has %s' % (label, name, mine[name], copied, theirs[name]))
        kind = modules[label]['type'].removeprefix('alpaka_serial_sync::')
        if kind not in (modules[copied]['type'].removesuffix('@alpaka'), hostModules[chain[copied]]['type']):
            wrong.append('%s has type %s' % (label, modules[label]['type']))
    # readers of the products that are deleted early
    for label in scheduled:
        for name, source in ((name, source) for name, sources in modules[label]['tags'].items() for source in sources):
            kind = modules[source]['type'].removeprefix('alpaka_serial_sync::').removesuffix('@alpaka') \
                if source in modules else ''
            if kind in EARLY_DELETED and name not in EARLY_DELETED[kind] and \
                    not modules[label]['parameters'][name].endswith(':queue'):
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
        legacy = modules[eventOfHits['pixelRecHits'][0]]
        if legacy['tags'].get('pixelRecHitSrc') != eventOfHits['pixelSoA']:
            wrong.append('%s is not made from %s' % (eventOfHits['pixelRecHits'], eventOfHits['pixelSoA']))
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
        wrong = compare(target, *[result.result() for result in results])
        failures += bool(wrong)
        print('%s %s %s' % ('FAIL' if wrong else 'ok  ', target.split('.')[-1], ','.join(modifiers)))
        for what in wrong:
            print('       ' + what)
sys.exit(1 if failures else 0)
