# Pixel link network (pT3 building, pT5 building)

One 19-48-48-1 network decides whether a pixel line segment (pLS) and an outer-tracker object belong to the same
particle:

- pT3 building: pLS + T3 (`SelectPixelTripletsFromMap` / `AddSelectedPixelTriplets`, `PixelTriplet.h`, working point
  `kWp_pT3`)
- pT5 building: pLS + T5 (`runPixelQuintupletDefaultAlgo`, `PixelQuintuplet.h`, working point `kWp_pT5`).

The pLS cross cleaning (`CrossCleanpLS`, `TrackCandidate.h`) uses no network: a leftover pLS is a duplicate of a pT3 or
pT5 track candidate with which it shares a pixel hit. There is no comparison with T5 or T4 track candidates: a pLS and a
T5 that the network links are linked at pT5 building, and the network is trained on pLS-T3 and pLS-T5 pairs only.

The 19 inputs are computed by `computeLinkTargetInputs` (`PixelTriplet.h`) in the order of the weights header
`src/alpaka/pT3NeuralNetworkWeights.h`: seed (log10 pT radius and its error, |eta|, eta error, quad flag), the dBeta of
the two pLS-to-segment pointing checks to the target's inner T3, the logs of the pLS helix residuals (r dphi and dz) at
the target's first anchor hit and of their largest values over all anchors, the target circle against the pLS
(curvature difference, centre distance, residual of the pLS inner hit, log10 of the target radius), the r-z slope of the
target anchors against the pLS dip, charge agreement, the target length and its first anchor radius. A non-finite input
maps to the lower clip bound of that input, in the training and in the C++. The working points are per (seed pT, seed
|eta|) cell of the layout of the T3, T4 and T5 networks: `dnn::kPtBins` (seed pT above 5 GeV or not) x `dnn::kEtaBins`
(seed |eta| in steps of `dnn::kEtaSize`, the last bin also above 2.5). The namespace `pt3dnn` and the file name
`pT3NeuralNetworkWeights.h` are kept from the pT3 network that this one replaces.

## Files

| file | what |
|---|---|
| `train_pixel_link_DNN.py` | `extract` (ntuple -> rows), `combine` (FIT rows per sample / use), `train` |
| `wp_pixel_link_DNN.py` | working-point tables, and with `--export` the weights header and the tables for the installer |
| `install_pixel_link_WP.py` | copies the header to `src/alpaka/` and the tables into `interface/alpaka/Common.h` |
| `parity_pixel_link_DNN.py` | C++ vs Python parity of an exported network |

`$WORK` is a work directory of your choice. The scripts read and write its `dump/`, `rows/`, `models/` and `export/`.
Section 1 runs in `RecoTracker/LSTCore` and its `standalone/` directory, sections 2 to 4 in `standalone/analysis/DNN`,
all in the standalone environment (`source setup.sh && cmsenv && source setup.sh` in `standalone/`).

## 1. Training rows: the `-d` build with the network switched off

The rows are the pT3 and pT5 objects of the standalone `-d` (CUT_VALUE_DEBUG) build of this code with the link working
point switched off, so that every (pLS, T3) and (pLS, T5) pair that passes the cuts in front of the network is built.
For every pT3 and pT5 that build writes the 19 network inputs and the logit (`pT3x_linkInputs`, `pT3x_linkLogit`,
`pT5x_...`), the best-matched sim of the pLS and of the target, each matched to more than 75 % of its hits
(`pT3x_plsSim`, `pT3x_t3Sim`, `pT5x_plsSim`, `pT5x_t5Sim`, -1 if none: a pLS must be fully matched), and the production
radius of the pLS sim (`pT3x_plsSimVxy`, `pT5x_plsSimVxy`). A row is true when both have a best-matched sim and it is
the same one. The link network decides nothing in this build, so the rows do not depend on its weights. Edits before the
build, in `RecoTracker/LSTCore`:

    sed -i 's/return logit > WP/return true || logit > WP/' src/alpaka/NeuralNetwork.h
    sed -i 's/float score = -logit;/float score = 0.f;/' src/alpaka/PixelTriplet.h src/alpaka/PixelQuintuplet.h
    sed -i 's/if (pixelSegments.partOfPT5()\[i_pLS\])/if (false)/' src/alpaka/PixelTriplet.h
    sed -i 's/if (triplets.partOfPT5()\[outerTripletIndex\])/if (false)/' src/alpaka/PixelTriplet.h
    sed -i 's/n_max_pixel_triplets = 5000;/n_max_pixel_triplets = 1000000;/' interface/Common.h
    cd standalone && source setup.sh && cmsenv && source setup.sh && lst_make_tracklooper -mCd

1. Every link is accepted (the working-point test of `passWP`: pT3 and pT5 building).
2. The pT3 and pT5 duplicate removals rank by a constant instead of the logit, so the network takes no decision anywhere
   in this build.
3. pT3 rows are also built for the pLS and T3s that a pT5 uses. Deployment skips them, but which ones a pT5 takes
   depends on the network: with every link accepted far more would be skipped than in deployment, so the rows keep them
   all.
4. The pT3 capacity is raised: with every link accepted the densest jets events have about 250000 pT3s, far above the
   deployed 5000 (pT5s stay below their capacity, at most about 10600 in one event).

The ntuple holds every created pT3 and pT5 (the pT3 / pT5 duplicate removals only set flags). One ntuple per input, the
CPU build, 16 streams, 100 events each (`-j N -I k` takes the events whose index is k modulo N):

    mkdir -p $WORK/dump
    lst_cpu -i <input> <sample flags> --pt3 --pt5 -v 1 -s 16 -o $WORK/dump/<tag>.root

Samples and split, by whole events. FIT (the `fit_*` tags) trains the network: dump these for section 2. VAL is the
`val_*` tags plus the HLT ttbar input `f5dd80d8` (six inputs, 467 events): it is never trained on and serves the parity
of section 4 and the scans of section 5. HOLDOUT is every other event (`event_3000.root` from entry 1000, the jets file
from entry 500, every other HLT input) and is never dumped.

| tag | input | flags |
|---|---|---|
| `fit_off_<k>`, k = 0..7 / `val_off_<k>`, k = 8, 9 | offline ttbar PU200: `event_3000.root` of the standalone `PU200RelVal` sample (RelValTTbar_14TeV, CMSSW_12_5_0_pre3) | `-p 0.8 -n 1000 -j 10 -I <k>` |
| `fit_jet_<k>`, k = 0..3 / `val_jet_4` | QCD high-pT jets without pileup, `trackingNtuple_jets_1000.root` | `-p 0.8 -J -n 500 -j 5 -I <k>` |
| `fit_hlt_ttbar_de923b86`, `fit_hlt_qcd_{06e0fec9,0730363c,08be16af,096ff017}` / `val_hlt_qcd_{0a2ca3ba,0c167b1c}` | HLT-chain inputs (below) | `-n -1 -p 0.8 -2 -3` |

The HLT-chain inputs are standalone input ntuples written by the Phase-2 HLT menu from RelVal ttbar and QCD (pT-hat
1800-2400 GeV) PU200 D121 RAW files, one per RAW file, named by the first eight characters of its file name. Their pLS
are the HLT pixel tracks (`hltInitialStepSeeds`), and their truth is the hard scatter only. The standalone reads the
D121 geometry when the D121 LST geometry files come first on `CMSSW_SEARCH_PATH`. `-2` turns the pLS duplicate cleaning
off and `-3` allows triplet pLS in track candidates, the defaults of the HLT module `hltLST`.

## 2. Rows, training

    python3 train_pixel_link_DNN.py extract $WORK <tag> [<tag> ...]     # dump/<tag>.root -> rows/tags/<tag>.npz
    python3 train_pixel_link_DNN.py combine $WORK                       # -> rows/fit_{off,jet,hlt}_{pt3,pt5}.npz
    python3 train_pixel_link_DNN.py train $WORK --out $WORK/models/pixel_link.pt

With several streams the ntuple holds the events in the order they finish, and `extract` orders them by a CRC of their sim
pT list, so the rows and the calibration split do not depend on the run. The defaults of `train` are the settings of the
shipped network (19-48-48-1, 120 epochs, seed 42, calibration split seed 42, 8 threads, loss share 1/2 per use). The
settings without a row in section 5 (sample shares, displaced weights, focal factor, clip quantiles, optimiser, batch
size, epochs, calibration fraction, hidden width, all in the docstring of `train_pixel_link_DNN.py`) and the log offset
`kLinkLogOffsetCm` are taken over from the earlier LST network trainings and were not tuned for this network. The
training uses only the FIT rows (26.0 million: pT3 / pT5 21.96 / 3.99 million, the HLT rows only where the pLS matches a
stored sim). Its calibration part, 20 % of the FIT events of each sample drawn once for their pT3 and pT5 rows, is held
out of the gradient: it selects the kept epoch and gives the working points, so VAL is left for the choices of section
5. The training is deterministic on the CPU for a fixed seed and thread count (torch 2.11): the shipped network keeps
epoch 79 (selector 0.98678), and a retrain from the same rows on the same machine type gives bit-identical weights.

## 3. Working points, export, install

    python3 wp_pixel_link_DNN.py $WORK $WORK/models/pixel_link.pt --export $WORK/export/pixel_link
    python3 install_pixel_link_WP.py --weights $WORK/export/pixel_link_pT3NeuralNetworkWeights.h \
        --table $WORK/export/pixel_link_kWp.h
    clang-format -i --style=file ../../../src/alpaka/pT3NeuralNetworkWeights.h ../../../interface/alpaka/Common.h

The defaults (`--r3 0.8 --r5 0.98`) are the shipped tables. The export writes the two tables with their comments, and
the installer replaces them in `Common.h`. Every cell has true prompt calibration rows (the fewest: 317 rows of 114
particles, pT5 above 5 GeV and |eta| above 2.25), and a cell without any is an error. The export also prints the largest
difference between the float32 header and torch on 10^5 offline FIT rows (1.9e-5 for the shipped network). The shipped
header and tables are the clang-format of the export, byte for byte (header md5 89a2d0a612ca5c7aba7341d825432a83): on
the same machine type, with the clang-format of this release, a fixed seed and a fixed thread count.

## 4. Parity of the C++

Install the export in the `-d` build of section 1 (its edits applied) and rebuild it. Dump one VAL input under a new
tag, since `lst_cpu` does not overwrite an output (here `par_off_8` with the flags of `val_off_8`), extract it, then

    python3 parity_pixel_link_DNN.py $WORK $WORK/models/pixel_link.pt $WORK/export/pixel_link par_off_8

prints per use the largest difference between the C++ logit (`pT3x_linkLogit`, `pT5x_linkLogit`) and the header in
Python and torch, and the rows where the C++ logit and the Python header logit fall on different sides of the cell's
working point (0 on the five VAL inputs of the table, largest C++ vs header difference 3.9e-5 for the shipped network).

## 5. Constants of the C++ and their justification

Scans: real standalone CPU runs of the six VAL inputs (467 events), compared with master on the same events. Objective =
sum over HLT ttbar, HLT QCD, offline and jets of z(all prompt) + z(pT 0.9-2 GeV), z = (gained - lost) / sqrt(gained +
lost) tracking particles. Tie band 2.0: a value within the band of the shipped one keeps the shipped one. Constraints,
counted per sample: no more duplicate track candidates than master (HLT ttbar, HLT QCD, offline), duplicate fraction
above 10 GeV within one standard error of master (the same three samples), offline fakes within one standard error, no
displaced efficiency row more than 2 sigma below master (every sample). The shipped tables fail three: the duplicates
and the high-pT duplicate fraction in HLT QCD, and the high-pT duplicate fraction offline. VAL is too small for the
duplicate rate at the HLT, so the pT5 table is also checked on the HLT menu (GPU, hltGeneralTracks vs master, 332 ttbar
and 500 QCD PU200 events).

| constant | value | justification |
|---|---|---|
| `kWp_pT3` | logit per cell | (1 - r) quantile of the true prompt links (pLS vxy < 2.5 cm) of the offline calibration rows of each cell, r = 0.8. Scan with the pT5 table at r = 0.98: r = 0.75 / 0.85 / 0.9 objective 29.59 / 34.48 / 36.46 vs 31.65. r = 0.75 is below the tie band and fails five constraints (the duplicates and the high-pT duplicate fraction in HLT ttbar added), r = 0.85 and 0.9 are above it and fail the same three. r = 0.9 was therefore measured against 0.8 on the HLT menu and in the offline workflow 34634.711: efficiency +0.02 / 0.00 % at the HLT and -0.01 / -0.07 % offline (ttbar / QCD), HLT duplicate rate 0.04 % lower, QCD efficiency for production radii of 32 to 63 cm 0.36 % (HLT) and 0.32 % (offline) lower. The scan gain does not show up as efficiency there, so r = 0.8 is kept |
| `kWp_pT5` | logit per cell | the same rule at r = 0.98. r = 0.97 gives more duplicate track candidates than master in every sample (+4 / +58 / +275 / +223 in HLT ttbar / HLT QCD / offline / jets, five constraints failed vs three). r = 0.985 is a tie (objective 30.39 vs 31.65, the same three constraints failed): it brings the HLT duplicate rate below master (-0.02 / -0.04 % vs +0.04 / +0.02 % at r = 0.98, ttbar / QCD), with the efficiency over master in jets +1.34 % vs +1.39 % (all prompt) and at the HLT +0.29 / +0.78 % vs +0.29 / +0.80 % |
| `kLinkDBetaScale` | 2 | pre-gate on each pointing dBeta at pT3 and pT5 building, and it also defines the training rows. x1.5 / x3 at inference: objective 32.77 / 30.52 vs 31.65 (ties), four / three constraints failed vs three |
| `kLinkLogOffsetCm` | 1e-3 cm | part of the input definition (log of a residual) the network is trained with, not scanned |
| radius criterion | master's `passRadiusCriterion` | kept: it is part of the pre-gate that defines the rows, and without it the network would see 2.0x (jets) / 1.24x (HLT QCD) as many pairs (rows of the section-1 build). Without it at inference the objective is 30.96 (tie), the net efficiency the same within one tracking particle in HLT ttbar, HLT QCD and offline and five lower in jets, the same three constraints failed |
| selected-pair list | max(nPLS, nT3 / `kPT3PairTripletsPerSlot`, `kPT3PairCapacityFloor`) = max(nPLS, nT3 / 16, 1024) slots | above the measured selected pairs per event: at most 0.61 per pLS (offline) and 0.039 per triplet (dense HLT QCD), filled to at most 0.63 on the HLT and offline samples. The jets sample needs the exact-size second selection run in 52 of its 100 events |
| launch shapes | pT5 `kPT5PLSPerBlock` 8 pLS per GPU block, pT3 network `kPT3PairsPerBlock` 128 threads | registers x threads within the per-block limit without fast math on every CUDA architecture (registers x threads at most 255 x 128 for pT5, 116 x 128 for the pT3 network: cuobjdump of the CMSSW build, sm_75 to sm_120). Decisions do not depend on them (uniform-element loops) |

Removed with this network: master's pT3 network and its 7 inputs, the pT3 / pT5 r-z and r-phi chi2s and their cut
tables, the pLS embedding network and its working points, the dPhi and betaOut cuts of the pointing checks, the high-pT
pT5 demotion, the dR2 < 1e-6 tests and the pLS-T5 embedding comparison of the pLS cross cleaning.
