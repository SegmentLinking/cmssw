# Training of TrackTorchClassifierAlpaka, the final track selection of the HLT

The network decides which `hltInitialStepTracks` become `hltGeneralTracks`. Retrain it when the tracks before it change,
for example with a new DNN of LST or other mkFit settings.

## 1. Ntuples

One HLT job per input file of the sample (GEN-SIM-DIGI-RAW, pileup 200), with the tracking on every event:

    cmsDriver.py Phase2 -s HLT:75e33_timing --processName=HLTX --conditions auto:phase2_realistic_T35 \
      --geometry ExtendedRun4D121 --era Phase2C22I13M9 --mc -n -1 --nThreads 8 --eventcontent FEVTDEBUGHLT \
      --customise SLHCUpgradeSimulations/Configuration/aging.customise_aging_1000 \
      --customise RecoTracker/FinalTrackSelectors/trackTorchClassifierNtuple.customiseTrackTorchClassifierNtuple \
      --inputCommands='keep *, drop *_hlt*_*_HLT, drop triggerTriggerFilterObjectWithRefs_l1t*_*_HLT' \
      --filein <file> --python_filename ntuple.py --no_exec
    cmsRun ntuple.py   # writes tracks.root, rename it for every input file

`model_20261226.pt` was trained with tracks that mkFit extended down to 0.9 GeV, now it goes down to 0.7 GeV. To repeat
that training, set `process.hltInitialStepTrackCandidatesMkFitConfig.minPt = 0.9` in `ntuple.py`.

The ttbar and QCD samples are all events of these files of
`/store/relval/CMSSW_20_0_0_pre1/<dataset>/GEN-SIM-DIGI-RAW/PU_150X_mcRun4_realistic_v1_STD_D121_RegeneratedGS_PU-v1/2590000`:

| option | dataset | events | files |
|---|---|---|---|
| `--background` | `RelValTTbar_14TeV` | 1300 | `0033230b-a131-453a-95c0-fe14d5027d1f`, `2f48fd37-d674-47e4-9d64-6db1c0b149c9`, `2f8203f3-42b2-4398-9b89-bcd94c47d691`, `324150f1-59dd-41c9-8cad-fbd868bd4eb9`, `337cd8c9-1d45-46f3-a589-c85fd5bd5ac5`, `34459d05-283f-4c9e-83c7-312b0fcd73c5`, `368e5e72-4ad0-4d3b-85af-d7028be15f5b`, `3cfa55a8-ec7c-41e4-b0a9-93a91746e97a`, `3e999c91-a567-4a40-b095-68e644b2e146`, `795569f1-d53a-4649-8998-88766b5fdcea`, `8652bc91-6927-4f2f-86a1-8de93b4cfbaa`, `de923b86-a678-47e3-9baa-2b1de1bdf330`, `f5dd80d8-5828-4091-b895-d426638253d2` |
| `--background` | `RelValQCD_Pt_1800_2400_14` | 1100 | `03b794c3-dede-4201-b0a2-279c27f5a723`, `057d0c1d-fc1f-4afe-a126-ac3b4524add1`, `058d0934-b40a-462b-893c-6edf5049a8c8`, `05933539-4050-46d1-a510-76ef18ac37a9`, `06e0fec9-22ac-4975-8ee4-5f32d1a07bb1`, `0730363c-fa12-46ba-a49a-df7cc275cf49`, `08be16af-fd11-46a8-aacd-e00573886713`, `096ff017-c8e1-4b93-ad36-83c0affee60d`, `0a2ca3ba-e102-4bec-8393-8d6f4a757167`, `0c167b1c-a995-4370-89e9-2abb44ea4a1b`, `3e037d66-22ce-441c-a080-c06217853ef0`, `3e3f5027-1310-42d5-8ba3-df609283760c`, `3eaef6a6-0883-4d12-baf9-522255495f72`, `3ed08348-9215-44ab-bca2-21e2d12d8bca`, `3fb7bef2-4073-488b-be50-c2956e9654c0`, `4246e7a2-2eab-49dc-8e63-147cfd804006`, `42b999a8-7d77-4630-b9b5-13b7a4e7ac19`, `43c23940-bb02-4401-bd00-76a5536abdc4`, `43e03baf-8204-44cf-8e65-71efa82421aa`, `453d9ab7-71ef-406f-99ba-46dd0e054580`, `47b3320b-a37d-4b86-ba2b-61df9b2265d9`, `47e8a8c5-5327-4f92-bfd0-9165fb546255` |

The third sample, for `--signal`, has 996 events with a displaced muon. The dataset is
`/DisplacedMuons_Pt-{2To10,10To30,30To100}_Dxy-0To3000-gun/Phase2Fall26DIGI-PU200_200X_mcRun4_realistic_v1-v2/GEN-SIM-DIGI-RAW`.
One in 400 of its events has a muon that starts at a radius below 60 cm and |z| below 30 cm, only such events are used.
Their numbers are in `mu_events.txt`. For these events add
`--customise_commands "process.source.eventsToProcess=cms.untracked.VEventRange('1:<event>','1:<event>',...)"`.

A track is true if more than 75% of its valid hits come from one charged particle of the same bunch crossing. The files of
the background need the truth of the pileup, because every true and every fake track of them is used. In the signal files
the truth of the pileup is not complete, so only the true tracks of the signal are used.

Fake tracks, true tracks of particles above 0.9 GeV that start at 2.5 to 60 cm, and true tracks of particles above 10 GeV
are rare. They get ten times the weight of the other true tracks. The tracks of all files are drawn from one pool, so more
background events lower the share of the muons, which are only about 900 of 4.9 million tracks. Keep the ratio of the events
in the table.

## 2. Training

    python3 train.py --background ttbar/*.root qcd/*.root --signal muons/*.root --output model.pt

It takes a few minutes on a GPU. For a test on events that were not in the training, add `--fold 0` and look only at the
events with event number % 5 == 0. The model takes the columns of `TrackTorchClassifierFeaturesSoA` as they are, every
transformation is inside the file.

## 3. Installation

Put the model under a new name into `RecoTracker/FinalTrackSelectors/data/TrackTorchClassifier/` of cms-data, and set this
name in `hltInitialStepTrackTorchClassifier_cfi.py` and the cut on the score in
`hltInitialStepTrackTorchClassifierOutput_cfi.py`. The cut belongs to the network and has to be chosen again with it.

For the choice of the cut, train one network per `--fold`, run the HLT with it on the events it has not seen, and take the
highest cut at which `hltGeneralTracks` lose no efficiency for particles from r < 2.5 cm against the network before, in
ttbar and in QCD.
