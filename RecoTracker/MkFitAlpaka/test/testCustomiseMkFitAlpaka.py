#!/usr/bin/env python3
# Configuration test of customizeHLTforMkFitAlpaka (procModifier, SerialSync clones, refusal outside the envelope);
# every scenario runs in its own interpreter, since a process's modifiers cannot change and the menu modules are shared.
import subprocess
import sys

MENUS = ('HLT_75e33_cff', 'HLT_75e33_timing_cff', 'HLT_75e33_trackingOnly_cff')
SCENARIOS = ['procModifier:' + menu for menu in MENUS] + ['customise', 'validation', 'alpakaAlone', 'otherFitConfig',
                                                          'stripQualityDB', 'noBuilding', 'v2p2Building',
                                                          'cloneEngineBuilding', 'standardBuilding', 'otherCreator',
                                                          'regionDirectionCreator', 'hitStates',
                                                          'trajectoryWithDeviceSeeds', 'trajectoryWithoutHitStates',
                                                          'validateHitStates',
                                                          'otherHostReader', 'unscheduledHostReader',
                                                          'hostReaderInInitialStep', 'muonSeedsSelector',
                                                          'deviceSeedRows', 'mkSeeder']


def runScenario(scenario):
    import FWCore.ParameterSet.Config as cms
    from Configuration.Eras.Era_Phase2C22I13M9_cff import Phase2C22I13M9
    from Configuration.ProcessModifiers.alpakaValidationHLT_cff import alpakaValidationHLT
    from Configuration.ProcessModifiers.mtd_at_hlt_cff import mtd_at_hlt
    from Configuration.ProcessModifiers.trackingMkFitAlpaka_cff import trackingMkFitAlpaka
    from Configuration.ProcessModifiers.trackingCKFFit_cff import trackingCKFFit
    import RecoTracker.MkFitAlpaka.customizeHLTforMkFitAlpaka as mkFitAlpaka

    # label -> module type after the customise; the menu modules it replaces must be gone
    deviceChain = {mkFitAlpaka.OT_DEVICE: 'MkFitAlpakaOTRecHitsProducer@alpaka',
                   mkFitAlpaka.EOH: 'MkFitAlpakaEventOfHitsProducer@alpaka',
                   mkFitAlpaka.BUILD_DEVICE: 'MkFitAlpakaBuildProducer@alpaka',
                   mkFitAlpaka.FIT_DEVICE: 'MkFitAlpakaFitDeviceProducer@alpaka',
                   mkFitAlpaka.OT_HITS: 'MkFitAlpakaPhase2ClusterIndexToHit',
                   'hltInitialStepTracks': 'MkFitAlpakaOutputTrackConverter'}
    # the end-to-end part: device LST input, seed hand-off and beam-line PCA states
    endToEnd = {mkFitAlpaka.LST_INPUT_DEVICE: 'MkFitAlpakaLstInputProducer@alpaka',
                mkFitAlpaka.MKFIT_SEEDS: 'MkFitAlpakaSeedHandoff@alpaka',
                mkFitAlpaka.OUTCONV_STATES: 'MkFitAlpakaOutConvStateProducer@alpaka'}
    replaced = (mkFitAlpaka.BUILD, mkFitAlpaka.FIT, mkFitAlpaka.CA_OT)
    # menu modules that leave the sequences (made on demand only for a remaining validation reader)
    unscheduled = (mkFitAlpaka.LST_INPUT, mkFitAlpaka.PIXEL_SEEDS, mkFitAlpaka.LST_SEEDS, mkFitAlpaka.OT_RECHITS)
    failures = []

    def check(condition, what):
        if not condition:
            failures.append(what)
        print('%s %s' % ('ok  ' if condition else 'FAIL', what))

    def types(process, labels):
        return {label: getattr(process, label).type_() if hasattr(process, label) else None for label in labels}

    def menuProcess(menu, *modifiers):
        process = cms.Process('HLTX', Phase2C22I13M9, *modifiers)
        process.load('HLTrigger.Configuration.' + menu)
        return process

    def inSequence(process, label):
        # moduleNames() includes the associated tasks: the device task's modules run on demand only
        holders = list(process.sequences_().values()) + list(process.paths_().values())
        return label not in process.hltMkFitAlpakaTask.moduleNames() and any(
            label in holder.moduleNames() for holder in holders)

    def checkDeviceChain(process, what):
        check(types(process, deviceChain) == deviceChain, '%s: device chain %s' % (what, types(process, deviceChain)))
        check(types(process, endToEnd) == endToEnd, '%s: end-to-end modules %s' % (what, types(process, endToEnd)))
        left = [label for label in replaced if hasattr(process, label)]
        check(not left, '%s: menu modules removed (left: %s)' % (what, left))
        scheduled = [label for label in unscheduled if inSequence(process, label)]
        check(not scheduled, '%s: menu modules out of the sequences (left: %s)' % (what, scheduled))
        build = getattr(process, mkFitAlpaka.BUILD_DEVICE)
        check(build.deviceSeeds.getModuleLabel() == mkFitAlpaka.MKFIT_SEEDS and
              [tag.getModuleLabel() for tag in build.statusInputs] == [mkFitAlpaka.LST_INPUT_DEVICE,
                                                                        mkFitAlpaka.MKFIT_SEEDS],
              '%s: device seeds, the status of the LST input and the hand-off in the build status' % what)
        check(process.hltLST.lstInput.getModuleLabel() == mkFitAlpaka.LST_INPUT_DEVICE,
              '%s: LST reads the device LST input' % what)
        # the legacy pixel chain off the device path: EventOfHits pixel rows in pixel rechit SoA order, the host map of
        # the rows (unscheduled), the device CPE from the SoA, no legacy pixel input of the LST input and the hand-off
        eoh = getattr(process, mkFitAlpaka.EOH)
        pix = getattr(process, mkFitAlpaka.PIX_HITS)
        check(eoh.pixelRowsFromSoA.value() and pix.type_() == 'MkFitAlpakaPixelClusterIndexToHit'
              and not inSequence(process, mkFitAlpaka.PIX_HITS)
              and pix.pixelSoA.value() == eoh.pixelSoA.value() and eoh.pixelSoA.getModuleLabel() != ''
              and all(getattr(process, label).pixelSoA.value() == eoh.pixelSoA.value()
                      for label in (mkFitAlpaka.FIT_DEVICE, mkFitAlpaka.BUILD_DEVICE)),
              '%s: EventOfHits pixel rows in SoA order, %s the host map of its rows' % (what, mkFitAlpaka.PIX_HITS))
        lstInput = getattr(process, mkFitAlpaka.LST_INPUT_DEVICE)
        handoff = getattr(process, mkFitAlpaka.MKFIT_SEEDS)
        lstInputLegacy = [name for name in ('pixelRecHits', 'pixelTracks')
                          if hasattr(lstInput, name) and getattr(lstInput, name).getModuleLabel() != '']
        if hasattr(lstInput, 'pixelTracksSoA'):  # the pixel-track CA: the device index from the device counts
            count = getattr(process, mkFitAlpaka.PIXEL_TRACK_COUNT, None)
            if lstInput.pixelTrackCount.getModuleLabel() != mkFitAlpaka.PIXEL_TRACK_COUNT or count is None or \
                    count.type_() != 'MkFitAlpakaPixelTrackCountProducer@alpaka':
                lstInputLegacy.append('pixelTrackCount')
        check(not lstInputLegacy and handoff.pixelTracks.getModuleLabel() == '',
              '%s: no legacy pixel input of the LST input (%s) and the hand-off (%s)'
              % (what, lstInputLegacy, handoff.pixelTracks.getModuleLabel()))

    def creatorSettings(module):
        return (module.seedCreatorMinOneOverPtError.value(), module.seedCreatorOriginTransverseErrorMultiplier.value(),
                module.seedPropagatorMaxDPhi.value())

    def menuCreator(process, label):
        pset = getattr(process, label).SeedCreatorPSet
        if hasattr(pset, 'refToPSet_'):
            pset = getattr(process, pset.refToPSet_.value())
        return pset

    def refused(build, reason, what):
        try:
            build()
        except RuntimeError as error:
            check(reason in str(error), '%s: refused (%s)' % (what, error))
            return
        check(False, '%s: accepted' % what)

    def customisedWith(modify):
        process = menuProcess(MENUS[0])
        modify(process)
        return mkFitAlpaka.customizeHLTforMkFitAlpaka(process)

    # host copies of the menu hit converters and EventOfHits, kept for readers outside the initial step
    host = {mkFitAlpaka.EOH + mkFitAlpaka.HOST: 'MkFitEventOfHitsProducer',
            mkFitAlpaka.PIX_HITS + mkFitAlpaka.HOST: 'MkFitSiPixelHitConverter',
            mkFitAlpaka.OT_HITS + mkFitAlpaka.HOST: 'MkFitPhase2HitConverter'}

    def otherReader(process, where):
        # a second mkFit building on the host hits, as the muon mkFit step: in its own path, in the initial step, or
        # in no path at all
        process.hltTestOtherMkFit = getattr(process, mkFitAlpaka.BUILD).clone(seeds='hltTestOtherSeeds')
        if where == 'path':
            process.hltTestOtherPath = cms.Path(process.hltTestOtherMkFit)
        elif where == 'initialStep':
            process.HLTInitialStepSequence += process.hltTestOtherMkFit

    def checkHostCopies(process, reader, holder, what):
        check(types(process, host) == host, '%s: host copies %s' % (what, types(process, host)))
        module = getattr(process, reader)
        tags = (module.eventOfHits.getModuleLabel(), module.pixelHits.getModuleLabel(),
                module.stripHits.getModuleLabel())
        check(tags == (mkFitAlpaka.EOH + mkFitAlpaka.HOST, mkFitAlpaka.PIX_HITS + mkFitAlpaka.HOST,
                       mkFitAlpaka.OT_HITS + mkFitAlpaka.HOST), '%s: %s reads %s' % (what, reader, tags))
        eoh = getattr(process, mkFitAlpaka.EOH + mkFitAlpaka.HOST)
        check((eoh.pixelHits.getModuleLabel(), eoh.stripHits.getModuleLabel()) == tags[1:],
              '%s: the host EventOfHits copy reads the host hit copies' % what)
        check(set(host) <= set(holder.moduleNames()), '%s: the host copies run where %s runs' % (what, reader))

    def checkNoHostCopies(process, what):
        left = [label for label in host if hasattr(process, label)]
        check(not left, '%s: no host copies without another reader (found %s)' % (what, left))

    if scenario.startswith('procModifier:'):
        menu = scenario.split(':')[1]
        process = menuProcess(menu, trackingMkFitAlpaka)
        checkDeviceChain(process, menu + ' with the procModifier')
        checkNoHostCopies(process, menu + ' with the procModifier')
    elif scenario == 'customise':
        # --customise on a menu loaded without procModifiers; a second application changes nothing
        menuFit = getattr(menuProcess(MENUS[0]), mkFitAlpaka.FIT)
        menuOutliers = (menuFit.estimateCut.value(), menuFit.maxNumberOfOutliers.value(),
                        menuFit.maxFractionOutliers.value())
        process = mkFitAlpaka.customizeHLTforMkFitAlpaka(menuProcess(MENUS[0]))
        checkDeviceChain(process, MENUS[0] + ' with --customise')
        # the menu fit's outlier rejection (cms-sw#52751) reaches the device fit
        fit = getattr(process, mkFitAlpaka.FIT_DEVICE)
        outliers = (fit.estimateCut.value(), fit.maxNumberOfOutliers.value(), fit.maxFractionOutliers.value())
        check(outliers == menuOutliers, MENUS[0] + ' with --customise: device fit outlier rejection %s (menu %s)'
              % (outliers, menuOutliers))
        dump = process.dumpPython()
        checkDeviceChain(mkFitAlpaka.customizeHLTforMkFitAlpaka(process), MENUS[0] + ' customised twice')
        check(process.dumpPython() == dump, MENUS[0] + ' customised twice: configuration unchanged')
    elif scenario == 'validation':
        process = menuProcess(MENUS[0], trackingMkFitAlpaka, alpakaValidationHLT)
        checkDeviceChain(process, MENUS[0] + ' with alpakaValidationHLT')
        # SerialSync clones of the device chain (not of the OT index map): alpaka_serial_sync:: device modules
        serial = {label + mkFitAlpaka.SERIAL: ('alpaka_serial_sync::' + moduleType.removesuffix('@alpaka')
                                               if moduleType.endswith('@alpaka') else moduleType)
                  for label, moduleType in deviceChain.items() if label != mkFitAlpaka.OT_HITS}
        check(types(process, serial) == serial, MENUS[0] + ' with alpakaValidationHLT: SerialSync clones %s'
              % types(process, serial))
        # the OT hit map is a size-only map: every converter makes its OT hits on demand
        converters = ['hltInitialStepTracks', 'hltInitialStepTracks' + mkFitAlpaka.SERIAL]
        check(all(getattr(process, label).otClustersOnDemand.getModuleLabel() == mkFitAlpaka.OT_CLUSTERS
                  for label in converters), MENUS[0] + ' with alpakaValidationHLT: OT hits on demand in %s' % converters)
    elif scenario == 'alpakaAlone':
        refused(lambda: menuProcess(MENUS[0], trackingCKFFit, trackingMkFitAlpaka), 'trackingCKFFit',
                'trackingMkFitAlpaka with trackingCKFFit')
    elif scenario == 'otherFitConfig':
        refused(lambda: customisedWith(lambda process: setattr(getattr(process, mkFitAlpaka.FIT), 'config',
                                                               cms.ESInputTag('', 'anotherIterationConfig'))),
                'config', 'menu fit with another iteration config')
    elif scenario == 'stripQualityDB':
        refused(lambda: customisedWith(lambda process: setattr(getattr(process, mkFitAlpaka.EOH),
                                                               'useStripStripQualityDB', cms.bool(True))),
                'useStripStripQualityDB', 'strip quality DB on')
    elif scenario == 'noBuilding':
        refused(lambda: customisedWith(lambda process: delattr(process, mkFitAlpaka.BUILD)), mkFitAlpaka.BUILD,
                'process without the mkFit building')
    elif scenario == 'v2p2Building':
        # MkFinderV2p2 on the device: the device building module gets the menu's routine, v2p2 in the menu
        process = customisedWith(lambda process: None)
        checkDeviceChain(process, 'menu building with its own buildingRoutine')
        routine = getattr(process, mkFitAlpaka.BUILD_DEVICE).buildingRoutine.value()
        check(routine == 'v2p2', 'menu building with its own buildingRoutine: device routine %s' % routine)
    elif scenario == 'cloneEngineBuilding':
        # the device chain ports MkFinderV2p2 only
        refused(lambda: customisedWith(lambda process: setattr(getattr(process, mkFitAlpaka.BUILD), 'buildingRoutine',
                                                               cms.string('cloneEngine'))),
                'buildingRoutine', 'menu building with buildingRoutine cloneEngine')
    elif scenario == 'standardBuilding':
        # the device chain ports MkFinderV2p2 only
        refused(lambda: customisedWith(lambda process: setattr(getattr(process, mkFitAlpaka.BUILD), 'buildingRoutine',
                                                               cms.string('standard'))),
                'buildingRoutine', 'menu building with buildingRoutine standard')
    elif scenario == 'otherCreator':
        # the device seed fits take the settings of the host creators they emulate and of the creators' propagator
        def modify(process):
            menuCreator(process, mkFitAlpaka.LST_SEEDS).MinOneOverPtError = 0.5
            menuCreator(process, mkFitAlpaka.PIXEL_SEEDS).OriginTransverseErrorMultiplier = 2.
            process.MaterialPropagator.MaxDPhi = 1.2

        process = customisedWith(modify)
        for label, expected in ((mkFitAlpaka.BUILD_DEVICE, (0.5, 1., 1.2)), (mkFitAlpaka.LST_INPUT_DEVICE, (1., 2., 1.2))):
            settings = creatorSettings(getattr(process, label))
            check(settings == expected, 'other creator settings: %s %s' % (label, settings))
    elif scenario == 'regionDirectionCreator':
        refused(lambda: customisedWith(lambda process: setattr(menuCreator(process, mkFitAlpaka.LST_SEEDS),
                                                               'forceKinematicWithRegionDirection', True)),
                'seed creator', 'LST seed creator with forceKinematicWithRegionDirection')
    elif scenario == 'hitStates':
        # the menu fit stores per-hit states: the device fit stores them and the conversion fills the TrackExtras
        process = customisedWith(lambda process: setattr(getattr(process, mkFitAlpaka.FIT), 'storeHitStates',
                                                         cms.bool(True)))
        checkDeviceChain(process, 'menu fit with storeHitStates')
        fit, conv = getattr(process, mkFitAlpaka.FIT_DEVICE), process.hltInitialStepTracks
        check(fit.storeHitStates.value() and conv.hitStates.getModuleLabel() == mkFitAlpaka.FIT_DEVICE,
              'storeHitStates: device fit %s, hitStates %s' % (fit.storeHitStates.value(), conv.hitStates.value()))
    elif scenario == 'trajectoryWithDeviceSeeds':
        # mtd_at_hlt: the Trajectories need the TrajectorySeed collection, which the device seed hand-off does not make
        refused(lambda: menuProcess(MENUS[0], trackingMkFitAlpaka, mtd_at_hlt), 'TrajectorySeed',
                'mtd_at_hlt with the device seed hand-off')
    elif scenario == 'trajectoryWithoutHitStates':
        refused(lambda: customisedWith(lambda process: setattr(process.hltInitialStepTracks, 'trajectoryInEvent',
                                                               cms.bool(True))),
                'storeHitStates', 'trajectoryInEvent without per-hit states')
    elif scenario == 'validateHitStates':
        refused(lambda: customisedWith(lambda process: setattr(getattr(process, mkFitAlpaka.FIT), 'validateHitStates',
                                                               cms.untracked.bool(True))),
                'validateHitStates', 'menu fit with validateHitStates')
    elif scenario == 'otherHostReader':
        # a scheduled reader of the host hits outside the initial step keeps host copies, made on demand in its path
        process = customisedWith(lambda process: otherReader(process, 'path'))
        checkDeviceChain(process, 'menu with another host-hit reader')
        checkHostCopies(process, 'hltTestOtherMkFit', process.hltTestOtherPath, 'menu with another host-hit reader')
    elif scenario == 'unscheduledHostReader':
        process = customisedWith(lambda process: otherReader(process, None))
        checkDeviceChain(process, 'menu with an unscheduled host-hit reader')
        checkNoHostCopies(process, 'menu with an unscheduled host-hit reader')
    elif scenario == 'hostReaderInInitialStep':
        refused(lambda: customisedWith(lambda process: otherReader(process, 'initialStep')), 'MkFitHitWrapper',
                'host-hit reader in the initial step')
    elif scenario == 'muonSeedsSelector':
        # the menu's muon mkFit step (HLTPhase2L3MuonsIOSequence with phase2MuonSeedsSelector), where the release has it
        try:
            from Configuration.ProcessModifiers.phase2MuonSeedsSelector_cff import phase2MuonSeedsSelector
        except ImportError:
            print('ok   phase2MuonSeedsSelector: not in this release, nothing to check')
            return len(failures)
        process = menuProcess(MENUS[0], trackingMkFitAlpaka, phase2MuonSeedsSelector)
        checkDeviceChain(process, MENUS[0] + ' with phase2MuonSeedsSelector')
        muon = 'hltPhase2MuonIOTrackCandidatesMkFit'
        if muon in process.HLTPhase2L3MuonsIOSequence.moduleNames():
            checkHostCopies(process, muon, process.HLTPhase2L3MuonsIOSequence, 'phase2MuonSeedsSelector')
        else:
            checkNoHostCopies(process, 'phase2MuonSeedsSelector without the muon mkFit step')
    elif scenario == 'mkSeeder':
        # phase2MkSeeder: the seeder (outside the initial step) reads the device EventOfHits and its pixel index map,
        # not the host copies of _keepHostHits
        from Configuration.ProcessModifiers.phase2MkSeeder_cff import phase2MkSeeder
        process = menuProcess(MENUS[0], trackingMkFitAlpaka, phase2MkSeeder)
        readers = [label for label, module in process.producers_().items()
                   if module.type_() in mkFitAlpaka._DEVICE_EOH_READERS and inSequence(process, label)]
        check(len(readers) >= 2, 'phase2MkSeeder: the seeder modules %s are scheduled' % readers)
        hosts = tuple(label + mkFitAlpaka.HOST for label in (mkFitAlpaka.EOH, mkFitAlpaka.PIX_HITS, mkFitAlpaka.OT_HITS))
        for label in readers:
            dump = getattr(process, label).dumpPython()
            check(not any('"%s"' % h in dump for h in hosts), 'phase2MkSeeder: %s reads no host copy' % label)
    elif scenario == 'deviceSeedRows':
        # pixel seeds other than the CA's with a producer of their generic device rows: the device LST input from the
        # rows (with the state at the last pixel hit as in hltInputLST), the hand-off with all their hits
        def modify(process):
            process.hltInputLST.pixelSeeds = ['otherPixelSeeds']
            process.hltInputLST.stateAtLastPixelHit = cms.bool(True)
            process.hltInputLST.stateAtLastPixelHitMaxPt = cms.double(2.)
            mkFitAlpaka._removeFromDirectSequences(process, getattr(process, mkFitAlpaka.PIXEL_SEEDS))
            setattr(process, mkFitAlpaka.DEVICE_PIXEL_SEEDS,
                    cms.EDProducer('OtherDevicePixelSeedsProducer@alpaka', stateAtLastPixelHit=cms.bool(True),
                                   stateAtLastPixelHitMaxPt=cms.double(2.)))
            process.HLTInitialStepSequence.insert(0, getattr(process, mkFitAlpaka.DEVICE_PIXEL_SEEDS))

        process = customisedWith(modify)
        checkDeviceChain(process, 'device seed rows')
        lstInput = getattr(process, mkFitAlpaka.LST_INPUT_DEVICE)
        check(lstInput.pixelSeeds.getModuleLabel() == mkFitAlpaka.DEVICE_PIXEL_SEEDS
              and lstInput.pixelSeedsPLSStates.value() == mkFitAlpaka.DEVICE_PIXEL_SEEDS + ':plsStates'
              and not hasattr(lstInput, 'pixelTracksSoA'), 'device seed rows: LST input from the rows')
        handoff = getattr(process, mkFitAlpaka.MKFIT_SEEDS)
        build = getattr(process, mkFitAlpaka.BUILD_DEVICE)
        check(handoff.includeFourthHit.value() and not build.seedCleaning.value()
              and build.pixelSeedStates.getModuleLabel() == mkFitAlpaka.LST_INPUT_DEVICE,
              'device seed rows: hand-off with all the seed hits, no seed cleaner')
        refused(lambda: customisedWith(lambda process: (modify(process), setattr(
            getattr(process, mkFitAlpaka.DEVICE_PIXEL_SEEDS), 'stateAtLastPixelHit', cms.bool(False)))),
                'stateAtLastPixelHit', 'device seed rows without the LST input\'s stateAtLastPixelHit')
    else:
        check(False, 'unknown scenario ' + scenario)
    return len(failures)


if len(sys.argv) > 1:
    sys.exit(1 if runScenario(sys.argv[1]) else 0)
failed = [scenario for scenario in SCENARIOS if subprocess.call([sys.executable, __file__, scenario]) != 0]
print('failed scenarios: %s' % failed if failed else 'all scenarios passed')
sys.exit(1 if failed else 0)
