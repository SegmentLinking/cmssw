# Pixel link network (pT3 building, pT5 building)

One 19-48-48-1 network decides whether a pixel line segment (pLS) and an outer-tracker object belong to the same
particle:

- pT3 building: pLS + T3 (`SelectPixelTripletsFromMap` / `AddSelectedPixelTriplets`, `PixelTriplet.h`, working point
  `kWp_pT3`);
- pT5 building: pLS + T5 (`runPixelQuintupletDefaultAlgo`, `PixelQuintuplet.h`, working point `kWp_pT5`).

The pLS cross cleaning (`CrossCleanpLS`, `TrackCandidate.h`) does not use the network: a leftover pLS is a duplicate of
a pT3 or pT5 track candidate with which it shares a pixel hit. It is not compared with T5 or T4 track candidates. A pLS
and a T5 that the network would link are already linked at pT5 building, so that comparison removes nothing. A T4
comparison through the network removes duplicates (VAL: 604 / 27 fewer offline / HLT QCD duplicate track candidates, HLT
duplicate rate -0.05 / -0.05 % instead of +0.03 / +0.02 % vs master, ttbar / QCD), but the network has no pLS-T4
training rows and the efficiency is higher without it (all prompt over master: VAL offline / HLT ttbar +0.49 / +0.67 %
without it vs +0.45 / +0.57 % with it, HLT +0.30 / +0.84 % vs +0.29 / +0.76 %).

The 19 inputs are computed by `computeLinkTargetInputs` (`PixelTriplet.h`) in the order of the weights header
`src/alpaka/pT3NeuralNetworkWeights.h`: seed (log10 pT radius and its error, |eta|, eta error, quad flag), the dBeta of
the two pLS-to-segment pointing checks to the target's inner T3, the pLS helix residuals (r dphi and dz) at the target's
first anchor hit and their largest values over all anchors, the target circle against the pLS (curvature difference,
centre distance, residual of the pLS inner hit), the r-z slope of the target anchors against the pLS dip, charge
agreement, the target length and its first anchor radius. The working points are per (seed pT, seed |eta|) cell:
`kLinkPtEdges` x `kLinkEtaEdges`.

## Files

| file | what |
|---|---|
| `train_pixel_link_DNN.py` | `extract` (ntuple -> rows), `combine` (rows per split / sample / use), `train` |
| `wp_pixel_link_DNN.py` | working-point tables; `--export` writes the weights header and the tables |
| `install_pixel_link_WP.py` | copies the header to `src/alpaka/` and the tables into `interface/alpaka/Common.h` |
| `parity_pixel_link_DNN.py` | C++ vs Python parity of an exported network |

## 1. Training rows: the `-d` build with the network switched off

The rows are the pT3 and pT5 objects of the standalone `-d` (CUT_VALUE_DEBUG) build of this code with the link working
point switched off, so that every (pLS, T3) and (pLS, T5) pair that passes the cuts in front of the network is built.
For every pT3 and pT5 that build writes the 19 network inputs and the logit (`pT3x_linkInputs`, `pT3x_linkLogit`,
`pT5x_...`), the sims matched to at least 75 % of the hits of the pLS and of the target (`pT3x_plsSim`, `pT3x_t3Sim`,
`pT5x_plsSim`, `pT5x_t5Sim`) and the production radius of the pLS sim (`pT3x_plsSimVxy`, `pT5x_plsSimVxy`). The link
network decides nothing in this build, so the rows do not depend on its weights. Edits before the build, in
`RecoTracker/LSTCore`:

    sed -i 's/return logit > WP::wp(ptBin, etaBin);/return true;/' src/alpaka/NeuralNetwork.h
    sed -i 's/float score = -logit;/float score = 0.f;/' src/alpaka/PixelTriplet.h src/alpaka/PixelQuintuplet.h
    sed -i 's/if (pixelSegments.partOfPT5()\[i_pLS\])/if (false)/' src/alpaka/PixelTriplet.h
    sed -i 's/if (triplets.partOfPT5()\[outerTripletIndex\])/if (false)/' src/alpaka/PixelTriplet.h
    sed -i 's/n_max_pixel_triplets = 5000;/n_max_pixel_triplets = 1000000;/' interface/Common.h
    cd standalone && source setup.sh && lst_make_tracklooper -mCd

1. Every link is accepted (the working-point test of `passWP`: pT3 and pT5 building).
2. The pT3 and pT5 duplicate removals rank by a constant instead of the logit (equal scores keep the lower index), so
   the network takes no decision anywhere in this build.
3. pT3 rows are also built for the pLS and T3s that a pT5 uses. Deployment skips them, but which ones a pT5 takes
   depends on the network: with every link accepted far more would be skipped than in deployment, so the rows keep them
   all.
4. The pT3 capacity is raised: with every link accepted the densest jets events have about 250000 pT3s, far above the
   deployed 5000 (pT5s stay below their capacity, at most about 10600 in one event).

The ntuple holds every created pT3 and pT5 (the pT3 / pT5 duplicate removals only set flags). One ntuple per input, the
CPU build, 16 streams, 100-event chunks:

    lst_cpu -i <input> <sample flags> --pt3 --pt5 -v 1 -s 16 -o $WORK/dump/<tag>.root

Samples and split (whole events; HOLDOUT events are never dumped; the scans of section 5 also run HLT ttbar `f5dd80d8`,
which is not dumped):

| tag | input | flags |
|---|---|---|
| `fit_off_<k>`, k = 0..7 / `val_off_<k>`, k = 8, 9 | offline ttbar PU200 `event_3000.root` (RelValTTbar_14TeV, CMSSW_12_5_0_pre3) | `-p 0.8 -n 1000 -j 10 -I <k>` |
| `fit_jet_<k>`, k = 0..3 / `val_jet_4` | jets sample `trackingNtuple_jets_1000.root` | `-p 0.8 -J -n 500 -j 5 -I <k>` |
| `fit_hlt_ttbar_de923b86`, `fit_hlt_qcd_{06e0fec9,0730363c,08be16af,096ff017}` / `val_hlt_qcd_{0a2ca3ba,0c167b1c}` | HLT-chain standalone inputs (Phase-2 HLT menu, Patatrack pixel seeds), one per ttbar / QCD PU200 RAW file named by its hash; the D121 geometry files on `CMSSW_SEARCH_PATH` | `-n -1 -p 0.8 -2 -3` |

## 2. Rows, training

    python3 train_pixel_link_DNN.py extract $WORK <tag> [<tag> ...]     # dump/<tag>.root -> rows/tags/<tag>.npz
    python3 train_pixel_link_DNN.py combine $WORK                       # -> rows/{fit,val}_{off,jet,hlt}_{pt3,pt5}.npz
    python3 train_pixel_link_DNN.py train $WORK --out $WORK/models/pixel_link.pt

With several streams the ntuple holds the events in the order they finish; `extract` orders them by a CRC of their sim
pT list, so the rows and the calibration split do not depend on the run. The defaults of `train` are the settings of the
shipped network (19-48-48-1, 120 epochs, seed 42, calibration split seed 42, 8 threads, loss share 1/2 per use). The
training uses only the FIT rows (26.0 million: pT3 / pT5 21.96 / 3.99 million, the HLT rows only where the pLS matches a
stored sim); the VAL rows are for the parity of section 4 (the choices of section 5 use real runs). It is deterministic
on the CPU for a fixed seed and thread count (torch 2.11): the shipped network keeps epoch 79 (selector 0.98678), and a
retrain from the same rows gives bit-identical weights.

## 3. Working points, export, install

    python3 wp_pixel_link_DNN.py $WORK $WORK/models/pixel_link.pt --export $WORK/export/pixel_link
    python3 install_pixel_link_WP.py --weights $WORK/export/pixel_link_pT3NeuralNetworkWeights.h \
        --table $WORK/export/pixel_link_kWp.h
    clang-format -i --style=file ../../../src/alpaka/pT3NeuralNetworkWeights.h ../../../interface/alpaka/Common.h

The defaults (`--r3 0.8 --z4 0.85 --r5 0.98`) are the shipped tables. The export also prints the largest difference
between the float32 header and torch on 10^5 offline FIT rows (1.9e-5 for the shipped network). The shipped header is
the clang-format of the export, byte for byte (md5 89a2d0a612ca5c7aba7341d825432a83).

## 4. Parity of the C++

With the export installed in the `-d` build of section 1, write the ntuple of one VAL input, extract it, then

    python3 parity_pixel_link_DNN.py $WORK $WORK/models/pixel_link.pt $WORK/export/pixel_link <tag>

prints per use the largest difference between the C++ logit (`pT3x_linkLogit`, `pT5x_linkLogit`) and the header in
Python and torch, and the rows whose C++ decision differs from the Python one at its working-point cell (0 on the five
VAL inputs, largest C++ vs header difference 3.9e-5 for the shipped network).

## 5. Constants of the C++ and their justification

Scans: real standalone CPU runs of the six VAL inputs (467 events), compared with master on the same events. Objective =
sum over HLT ttbar, HLT QCD, offline and jets of z(all prompt) + z(pT 0.9-2 GeV), z = (gained - lost) / sqrt(gained +
lost) tracking particles; tie band 2.0; constraints: no more duplicates than master, high-pT duplicate fraction within
one standard error, offline fakes within one standard error, no displaced row more than 2 sigma below master. VAL is too
small for the duplicate rate at the HLT, so the pT5 table is also checked on the HLT menu (GPU, hltGeneralTracks vs
master, 332 ttbar and 500 QCD PU200 events).

| constant | value | justification |
|---|---|---|
| `kWp_pT3` | logit per cell | (1 - r) quantile of true prompt links (pLS vxy < 2.5 cm) of the offline calibration rows, r = 0.8, lowest-pT barrel cell r = 0.85; scan with the pT5 table at r = 0.98: r = 0.75 / 0.85 / 0.9 objective 31.88 / 35.26 / 34.81 vs 33.46 (ties), the same three constraints failed |
| `kWp_pT5` | logit per cell | the same rule at r = 0.98: r = 0.97 gives more duplicate track candidates than master in every sample (+13 / +48 / +239 / +159 in HLT ttbar / HLT QCD / offline / jets, six constraints failed vs three); r = 0.985 brings the HLT duplicate rate below master (-0.03 / -0.04 % vs +0.03 / +0.02 % at r = 0.98, ttbar / QCD) but costs efficiency (jets all prompt over master +1.28 % vs +1.46 %, HLT +0.29 / +0.78 % vs +0.30 / +0.84 %) |
| `kLinkPtEdges` {2, 5, 10, 25, 50} GeV, `kLinkEtaEdges` {1.1, 1.7} | cells | the cell layout of the working points; a cell with fewer than 200 calibration rows or 100 particles copies the cell below it in pT |
| `kLinkDBetaScale` | 2 | pre-gate on each pointing dBeta at pT3 and pT5 building; it also defines the training rows; x1.5 / x3 at inference: objective 34.57 / 32.21 vs 33.46 (ties), four / three constraints failed vs three |
| `kLinkLogOffsetCm` | 1e-3 cm | part of the input definition (log of a residual) the network is trained with; not scanned |
| radius criterion | master's | kept: it is part of the pre-gate that defines the rows, and without it the network would see 2.0x (jets) / 1.24x (HLT QCD) as many pairs (rows of the section-1 build); without it at inference the objective is 32.87 (tie), the net efficiency the same within one tracking particle per sample, two constraints failed instead of three |
| selected-pair list | max(nPLS, nT3 / 16, 1024) slots | above the measured selected pairs per event: at most 0.61 per pLS (offline) and 0.042 per triplet (dense HLT QCD); filled to at most 0.66 on the HLT and offline samples; the jets sample needs the exact-size second selection run in 51 of its 100 events |
| launch shapes | pT5 8 pLS per GPU block, pT3 network 128 threads | registers x threads within the per-block limit without fast math on every CUDA architecture (registers x threads at most 255 x 128 for pT5, 118 x 128 for the pT3 network: cuobjdump of the CMSSW build, sm_75 to sm_120); decisions do not depend on them (uniform-element loops) |

Removed with this network: master's pT3 network and its 7 inputs, the pT3 / pT5 r-z and r-phi chi2 cut tables, the pLS
embedding network and its working points, the betaOut cut of the pointing checks, the high-pT pT5 demotion, the dR2 <
1e-6 tests and the pLS-T5 embedding comparison of the pLS cross cleaning.