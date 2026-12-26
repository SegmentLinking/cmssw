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

| option | dataset | events |
|---|---|---|
| `--background` | `/RelValTTbar_14TeV/CMSSW_20_0_0_pre1-PU_150X_mcRun4_realistic_v1_STD_D121_RegeneratedGS_PU-v1/GEN-SIM-DIGI-RAW` | 1300 |
| `--background` | `/RelValQCD_Pt_1800_2400_14/CMSSW_20_0_0_pre1-PU_150X_mcRun4_realistic_v1_STD_D121_RegeneratedGS_PU-v1/GEN-SIM-DIGI-RAW` | 1100 |
| `--signal` | `/DisplacedMuons_Pt-{2To10,10To30,30To100}_Dxy-0To3000-gun/Phase2Fall26DIGI-PU200_200X_mcRun4_realistic_v1-v2/GEN-SIM-DIGI-RAW`, only events with a muon that starts at r < 60 cm and \|z\| < 30 cm | 996 |

A track is true if more than 75% of its valid hits come from one charged particle of the same bunch crossing. The files of
the background need the truth of the pileup, because every true and every false track of them is used. In the signal files
the truth of the pileup is not complete, so only the true tracks of the signal are used.

False tracks, true tracks of particles above 0.9 GeV that start at 2.5 to 60 cm, and true tracks of particles above 10 GeV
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
