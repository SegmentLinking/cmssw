#!/usr/bin/env python3
"""Train the 3-class T3 DNN (fake / prompt / displaced) with the training core, options and outputs of train_T5_DNN.py;
replaces train_T3_DNN.ipynb.

Training samples: README.md; ttbar, QCD jets and displaced muons, all with pileup 200.
Recipe, where it differs from the T5 one: the classes keep their natural ratio (--natural-weights --no-tier), because
the T3 scores also rank single T3s against a background far larger than the signal; true T3s of particles below the
pT that LST can reconstruct are dropped (--min-true-pt); T3s that no track candidate uses count more
(--leftover-weight), because the same scores select T3s as track candidates; true displaced T3s above 5 GeV, which are
rare in ttbar and QCD, are joined by those of the displaced muons (--displaced-only) and get more weight where all of
them in a bin of pT and dcaXY are below a fixed fraction of the fakes (--min-displaced). Above 3 cm of dcaXY the
fraction is ten times smaller (--min-displaced-far), because a larger one finds few more muons and lets more fakes with
a high pT and a large dcaXY pass; the epoch is chosen on the weighted validation loss.
Inputs (--groups, all by default = the order of t3dnn::runInference):
    base    = the 14 inputs of the first T3 DNN: anchor-hit eta/phi/z/r and deltas, log10 radius, betaIn
    mddir   = MD-direction log-likelihood of each of the three MDs
    rz      = r-z residual of the middle anchor hit (asinh)
    density = MDs in the module of each MD (log10(1 + x))
    dca     = dcaXY of the circle through the anchor hits (log10(1 + x), saturated like the T5 input)
    width   = strips per cluster of the six hits (at most kMaxClustSize), anchor and other hit of each MD
    around  = MDs that use a hit, product over the six hits (log10), and chi2 of the best segment that continues the T3
              inwards (log10(1 + x))
The script checks that the current weights header, evaluated on the rebuilt inputs, reproduces the written T3 scores.
Production model of 2026-12:
  python3 train_T3_DNN.py --lab pu='samples_t3/pu/chunk_*.root' --lab qcd='samples_t3/qcd/chunk_*.root' \
      --lab mu='samples_t3/mu/chunk_*.root' --displaced-only mu --share qcd=0.25 --ref pu --max-fakes 1.5e7 --no-tier \
      --natural-weights --min-true-pt 0.85 --leftover-weight 30 --min-displaced 0.03 --min-displaced-far 0.003 \
      --select loss --start-from-current --lr 3e-4 --epochs 30 --batch 32768 --tag sel
"""
import glob
import importlib.util
import math
import os
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("t5train", os.path.join(HERE, "train_T5_DNN.py"))
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)

KETA_NORM, KPHI_NORM, KZ_MAX, KR_MAX = 2.5, math.pi, 224.149505, 98.932365  # dnn::t3dnn constants (Common.h)
KRZ_NORM = 0.1  # dnn::t3dnn::kRzResidual_norm
KMAX_CLUST_SIZE = 8  # kMaxClustSize
KLOG_DCA_MAX = 1.4913617  # log10(1 + 30 cm), dnn::kLogDcaMax
MAX_HITS_IN_TCS = 1  # a T3 left over by the track candidates may share this many hits with them
K2RINV1GEV = 2.99792458e-3 * 3.8 / 2  # k2Rinv1GeVf
MATCH_FRAC = 0.75  # a T3 is true if more than this fraction of its hits comes from one simulated track
GROUPS = {
    "base": ["eta1", "absPhi1", "z1", "r1"] + [f"{q}{b}{a}" for a, b in [(1, 2), (2, 3)]
                                               for q in ("dEta", "dPhi", "dZ", "dR")] + ["logR", "betaIn"],
    "mddir": ["mdDirW0", "mdDirW1", "mdDirW2"],
    "rz": ["asinh_rzResidual"],
    "density": ["log1p_nMDMod0", "log1p_nMDMod1", "log1p_nMDMod2"],
    "dca": ["log1p_dcaXY"],
    "width": [f"clustSize{i}" for i in range(6)],
    "around": ["log_hitSharing", "log1p_inwardChi2"],
}
SHIPPED = [n for g in GROUPS.values() for n in g]  # input order of t3dnn::runInference


def load_sample(pattern):
    import awkward as ak
    import uproot
    files = sorted(glob.glob(pattern))
    assert files, f"no files for {pattern}"
    t3b = ["t3_radius", "t3_betaIn", "t3_pMatched", "t3_sim_pt", "t3_sim_vxy", "t3_fakeScore", "t3_promptScore",
           "t3_displacedScore", "t3_nHitsInTCs", "t3x_rzResidual", "t3x_dcaXY",
           "t3x_hitSharing", "t3x_inwardChi2"]
    t3b += [f"t3x_{n}{i}" for n in ("mdDirW", "nMDMod") for i in range(3)]
    t3b += [f"t3x_clustSize{i}" for i in range(6)]
    hb = [f"t3_anchor_{i}_{p}" for i in range(3) for p in ("eta", "phi", "z", "r")]
    cols, prov = [], []
    for ic, fn in enumerate(files):
        done = fn + ".done"
        prov.append(open(done).read().strip() if os.path.exists(done) else "NO .done FILE")
        a = uproot.open(fn)["tree"].arrays(t3b + hb)
        n = ak.to_numpy(ak.num(a["t3_radius"]))
        cols.append(({k: ak.to_numpy(ak.flatten(a[k])) for k in t3b + hb},
                     np.repeat(np.arange(len(n)) + ic * 100000, n)))
        tr.log(f"  {os.path.basename(fn)}: {n.sum()} T3s, {len(n)} events")
    f = {k: np.concatenate([c[0][k] for c in cols]) for k in cols[0][0]}
    H = {(i, p): f.pop(f"t3_anchor_{i}_{p}") for i in range(3) for p in ("eta", "phi", "z", "r")}
    f["t3_isFake"] = (f["t3_pMatched"] <= MATCH_FRAC).astype(np.int8)
    f["t3_pt"] = f["t3_radius"] * K2RINV1GEV * 2
    f["t3_isLeftover"] = f["t3_nHitsInTCs"] <= MAX_HITS_IN_TCS
    return H, f, np.concatenate([c[1] for c in cols]), prov


def build_features(H, f):
    """Named inputs exactly as computeT3DnnFeatures (Triplet.h) and t3dnn::runInference (NeuralNetwork.h) build them."""
    X = {}
    eta = [np.abs(H[(k, "eta")]) for k in range(3)]
    phi = [H[(k, "phi")] for k in range(3)]
    z = [np.abs(H[(k, "z")]) for k in range(3)]
    r = [H[(k, "r")] for k in range(3)]
    X["eta1"], X["absPhi1"] = eta[0] / KETA_NORM, np.abs(phi[0]) / KPHI_NORM
    X["z1"], X["r1"] = z[0] / KZ_MAX, r[0] / KR_MAX
    for a in range(2):
        b = a + 1
        dphi = np.remainder(phi[b] - phi[a] + math.pi, 2 * math.pi) - math.pi  # cms::alpakatools::deltaPhi
        X[f"dEta{b + 1}{a + 1}"] = eta[b] - eta[a]
        X[f"dPhi{b + 1}{a + 1}"] = dphi / KPHI_NORM
        X[f"dZ{b + 1}{a + 1}"] = (z[b] - z[a]) / KZ_MAX
        X[f"dR{b + 1}{a + 1}"] = (r[b] - r[a]) / KR_MAX
    X["logR"] = np.log10(f["t3_radius"])
    X["betaIn"] = f["t3_betaIn"]
    for i in range(3):
        X[f"mdDirW{i}"] = f[f"t3x_mdDirW{i}"]
        X[f"log1p_nMDMod{i}"] = np.log10(1.0 + f[f"t3x_nMDMod{i}"])
    X["asinh_rzResidual"] = np.arcsinh(f["t3x_rzResidual"] / KRZ_NORM)
    for i in range(6):
        X[f"clustSize{i}"] = f[f"t3x_clustSize{i}"] / KMAX_CLUST_SIZE
    X["log_hitSharing"] = np.log10(f["t3x_hitSharing"])
    X["log1p_inwardChi2"] = np.log10(1.0 + f["t3x_inwardChi2"])
    X["log1p_dcaXY"] = np.minimum(np.log10(1.0 + f["t3x_dcaXY"]), KLOG_DCA_MAX)
    return X


def parity(X, f, header):
    """The current T3 DNN (header, first inputs in SHIPPED order) on the rebuilt features must reproduce the scores."""
    layers = tr.read_header_mlp(header)
    p = tr.softmax_mlp(np.stack([X[n] for n in SHIPPED[:layers[0].shape[0]]], axis=1), layers)
    old = np.stack([f["t3_fakeScore"], f["t3_promptScore"], f["t3_displacedScore"]], axis=1)
    d = np.abs(p - old).max(axis=1)
    fin = np.isfinite(d)
    return float(d[fin].max()), float((d[fin] < 1e-4).mean())


T3 = types.SimpleNamespace(PREFIX="t3_", GROUPS=GROUPS, load_sample=load_sample, build_features=build_features,
                           parity=parity, WEIGHTS="T3NeuralNetworkWeights.h")

if __name__ == "__main__":
    tr.main(T3)
