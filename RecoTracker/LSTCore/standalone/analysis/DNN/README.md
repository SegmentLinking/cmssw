# Retraining the T3, T5 and T4 DNNs and the embeddings

Order: T3, T5, T4, embeddings. Install each new DNN before making the samples of the next one: the T5 and T4 DNNs read
the scores of their two T3s, T5s take T3s away from T4s, and the embedding of a T5 also reads the T3 scores.

## 1. Training samples

Switch off the creation cut of the DNN to be trained, and only that one: in `src/alpaka` replace the statement below by
`(void)inference;`. Never commit this.

| DNN | file: function | statement |
|---|---|---|
| T3 | `Triplet.h`: `runTripletConstraintsAndAlgo` | the two lines `if (!inference)  // T3-building cut`, `return false;` |
| T5 | `Quintuplet.h`: `runQuintupletSelectionOuter` | the two lines `if (!inference)  // T5-building cut`, `return false;` |
| T4 | `Quadruplet.h`: `runQuadrupletDefaultAlgo` | the three lines `if (!inference) {`, `return false;`, `}` |

In `standalone/LST/Makefile`, `CXXFLAGS_CPU`, replace `-Ofast -fno-reciprocal-math` by
`-O3 -ffp-contract=off -fno-fast-math`, also only for the samples. The ntuple takes the T5 and T4 inputs from a second
calculation after the selection. With fast math the two round differently, and the input check of `train_T5_DNN.py`
fails.

For the embeddings (`train_embedding_DNN.py`, options `--t5 --t5dnn --pls`) every cut stays on.

Build with the DNN input branches (`-d`) and run every input file of the samples:

    lst_make_tracklooper -mCd
    S=samples_t3; O="-p 0.8 -s 1 -w 1 --t3dnn"    # T5: samples_t5, --t5 --t5dnn, T4: samples_t4, --t4 --t4dnn
    lst_cpu -i ttbar_<file>.root -n 100 --nsplit_jobs 2 --job_index 0 $O -o $S/pu/chunk_<file>_0.root  # and 1
    lst_cpu -i qcd_<file>.root -n 50 $O -o $S/qcd/chunk_<file>_0.root
    lst_cpu -i mu_<file>.root -n -1 $O -o $S/mu/chunk_<file>_0.root  # only for the T3 and T4 DNNs

Use one stream per job (`-s 1`) and run the jobs in parallel. The held-out events are chosen by their place in the file,
and several streams write them in a random order.

The samples have pileup 200 and the geometry D121. The first two are 500 ttbar and 500 QCD events, all events of these
files of
`/store/relval/CMSSW_20_0_0_pre1/<dataset>/GEN-SIM-DIGI-RAW/PU_150X_mcRun4_realistic_v1_STD_D121_RegeneratedGS_PU-v1/2590000`:

| sample | dataset | files |
|---|---|---|
| pu | `RelValTTbar_14TeV` | `01131c24-728d-4ea0-850b-800a85023820`, `040e0617-27dc-487c-9f25-4002cae4d200`, `052197a8-b7fe-46a2-a0d1-9f52b1cb9d43`, `0d00859c-e6ec-406a-b874-c1056648e8bb`, `0ec4fed1-22bb-47cd-9c42-aaf24500bbf0` |
| qcd | `RelValQCD_Pt_1800_2400_14` | `0cd6b8b2-7c14-4e6c-b21b-64bc6e98b351`, `0fda055f-1074-4df1-b745-21a39ca5dc2f`, `10250ed3-36c5-4663-bc60-7a05b38ead18`, `145ff24f-df62-4a05-870b-1f6775ae8384`, `1f833fcb-dbd4-484a-a5ae-1a2e7f7e7ee6`, `1fe20d9a-9bed-4aa0-b1cb-ad456ed8f04e`, `2249b324-4e12-4dd4-963a-414fc9c10d46`, `2395cf16-32ec-415c-93a4-5ac84df54db3`, `26161261-63f2-47a5-a8b2-e652baca4e87`, `274b3347-cd2e-481e-96b1-f85c387a6d50` |

The third one, `mu`, has 653 events with a displaced muon, because ttbar and QCD have hardly any displaced particle
above 10 GeV. It is used for the training of the T3 and T4 DNNs. The dataset is
`/DisplacedMuons_Pt-{2To10,10To30,30To100}_Dxy-0To3000-gun/Phase2Fall26DIGI-PU200_200X_mcRun4_realistic_v1-v2/GEN-SIM-DIGI-RAW`.
One in 400 of its events has a muon that starts at a radius below 60 cm and |z| below 30 cm, only such events are used.
Their numbers are in `mu_events.txt`. Only the true displaced T3s and T4s of this sample are in the training
(`--displaced-only`). Its fakes are not used, because the truth of the pileup is incomplete in these files. The
docstrings of `train_T3_DNN.py` and `train_T4_DNN.py` explain how much they count.

Never train on the events of the evaluation: leave these files and events out of it.

`lst_cpu` reads tracking ntuples of the HLT tracking, with every event (no level-1 selection), the pixel seeds of LST
(`hltInitialStepSeeds`), `ph2_clustSize`, and the truth of all charged particles including pileup. The files hold no
SimHits of the pileup, so the truth of its hits comes from the digi links. The ntuples are made with

    cmsDriver.py Phase2 -s L1P2GT,HLT:75e33_timing,VALIDATION:@hltValidation --processName=HLTX \
      --conditions auto:phase2_realistic_T35 --geometry ExtendedRun4D121 --era Phase2C22I13M9 --mc --accelerators cpu \
      --datatier DQMIO --eventcontent DQMIO --filein file:<input>.root -n -1 --nThreads 8 \
      --inputCommands='keep *, drop *_hlt*_*_HLT, drop triggerTriggerFilterObjectWithRefs_l1t*_*_HLT' \
      --customise SLHCUpgradeSimulations/Configuration/aging.customise_aging_1000,Validation/RecoTrack/customiseTrackingNtuple.customiseTrackingNtupleLSTTraining

Older ntuples without `ph2_clustSize` cannot be used, the T3 inputs `width` would all be 0 and the direction test of the
segments too strict.

The module maps of the standalone are those of the default geometry. Those of D121 are made in a CMSSW area by

    D=<directory>/RecoTracker/LSTCore/data/OT800_IT615_pt0.8; mkdir -p $D
    cmsRun $CMSSW_RELEASE_BASE/src/RecoTracker/LSTGeometry/test/dumpLSTGeometry.py \
      --geometry Run4D121 --ptCut 0.8 --binaryOutput --outputDirectory $D/

and used with `export CMSSW_SEARCH_PATH=<directory>:$CMSSW_SEARCH_PATH` after `source setup.sh`.

## 2. Training

The command in the docstring of `train_T{3,5,4}_DNN.py` and `train_embedding_DNN.py` is the one of the shipped model.
The samples of the shipped T3 and T5 DNNs and of the embeddings were made without the direction tests of the segments and
T3s, with the code of the commit that last changed `src/alpaka/T3NeuralNetworkWeights.h`. Only the T4 DNN was trained
behind these tests. Behind them the T3 and T5 DNNs trained again gave a lower displaced efficiency in QCD at the same
number of fakes. The counts under `1.0` in `T3_DNN_WP_tables.md` belong to the samples without the tests.
Each script first checks that the DNN of the current weights header, evaluated on the rebuilt inputs, gives the scores
or the T5 embeddings in the ntuples (the ntuples have no embeddings of the pixel seeds).
`--start-from-current` continues from these weights, those of the version before (`git log` of the header). Start from
random weights when the inputs change, and compare several seeds then: they differ by more than most changes of the code.
`--max-fakes` thins the fakes below 5 GeV of a sample, so that all of it fits into the memory of the GPU.

## 3. Working point and installation

`wp_T{3,5,4}_DNN.py --export` writes the weights header and the `kWp` table, `install_T{3,5,4}_WP.py` puts them into
`src/alpaka` and `interface/alpaka/Common.h`, then run clang-format on the weights header. The shipped tables let
a fixed number of fakes per bin pass in ttbar and QCD together. The table of the T4s has a second limit, the number of
T4s from prompt particles, which are duplicates of pixel tracks. In the complete detector T5s take most of their T3s
away, with a dead layer in the barrel there are many of them. The scripts read these numbers from the records
`T{3,5,4}_DNN_WP_tables.md` (under `1.0` for the T3, `fakes1.0` for the T5, `Target` for the T4). They are counts, valid
for the held-out events of the samples above. A bin with fewer entries than its target gets no cut. Above 5 GeV some
bins have few entries: the cut rests on a few tens of fake T5s at |eta| > 2 and on less than a hundred prompt T4s at
|eta| < 1.5, and can move a lot with the next training.

For other samples the target has to be measured again:

- `--targets samples --common-h <file>`: the reference is the DNN that made the training samples, with the cut in the
  `Common.h` of that version. Make the samples with the DNN that is to be replaced, in code that already writes the new
  inputs. The T3 script reads a single table `kWp`, not the two tables `kWp_prompt` and `kWp_displaced` of older code.
- T5 and T4, `--ref-run pu=... --ref-run qcd=...`: the reference is a run of another version on the same events. Build
  it with `lst_make_tracklooper -mCd`, remove no cut, and run the pu and qcd chunks with `--t5 --t5dnn --t4 --t4dnn`.
  One reference run serves both.

`kWpTC` in `Common.h`, the smallest ratio of the displaced and fake scores of a T3 as track candidate, is not derived
by these scripts. It is only valid for the weights it was chosen with: choose it again after every training of the T3
DNN, as the last step. Build CMSSW with several values, run the HLT menu with its tracking validation on ttbar and QCD
events with pileup 200 that are not in the training, and compare fake rate and efficiency against production radius of
`hltGeneralTracks`. A lower value finds more displaced particles and lets more fakes pass. The shipped value is the
one where the fake rate of these final tracks is about 0.2 percentage points above that of the code before T3s became
track candidates. The output of `lst_cpu` alone is not enough, mkFit and the final selection remove part of the fakes.

`T{3,5,4}_DNN_WP_tables.md` are the records of all tables (`--md`). `parity_T{3,5,4}_DNN.py` compares the C++ scores
of the installed DNN with the model in python.
