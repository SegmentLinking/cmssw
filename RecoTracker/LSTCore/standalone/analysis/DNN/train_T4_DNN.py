#!/usr/bin/env python3
"""Train the 3-class T4 DNN with the recipe of train_T5_DNN.py (whose training core, options and outputs it reuses).

Training samples: README.md; the same two samples and shares as for T5, and the true displaced T4s of the displaced
muons as for T3 (--displaced-only), because ttbar and QCD have hardly any above 10 GeV. True displaced T4s above 5 GeV
get more weight where all of them in a bin of pT and dcaXY are below a fixed fraction of the fakes (--min-displaced, and
--min-displaced-far above 3 cm of dcaXY). For T4s these options use the reconstructed pT, because the ntuple does not have
the simulated one. The shipped model was trained with --no-tier: the extra loss weights that the T5 recipe gives displaced
true objects on the reference sample (x8 for 1 <= vxy < 5 cm, x16 for vxy >= 5 cm) are off, because the T4 population is
already mostly displaced.
Inputs (--groups, all by default = the shipped 32): those of the T5 DNN with four anchors (inner T3 slots 0,2,4 and outer
T3 slot 4) instead of five, and without the bridge radius. A T4 has none, its two T3s share a segment.
The script checks that the current weights header, evaluated on the rebuilt inputs, reproduces the written T4 scores.
Shipped model, from random weights:
  python3 train_T4_DNN.py --lab pu='samples_t4/pu/chunk_*.root' --lab qcd='samples_t4/qcd/chunk_*.root' \
      --lab mu='samples_t4/mu/chunk_*.root' --displaced-only mu --share qcd=0.25 --ref pu --max-fakes 1.5e7 --no-tier \
      --min-displaced 0.3 --min-displaced-far 0.03 --tag sel
"""
import glob
import importlib.util
import os
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("t5train", os.path.join(HERE, "train_T5_DNN.py"))
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)

RADII = ("inner", "outer")
GROUPS = tr.groups(4, RADII)
SHIPPED = [n for g in GROUPS.values() for n in g]  # input order of t4dnn::runInference
# anchor MDs: inner T3 slots 0,2,4 and outer T3 slot 4 (C++: seg1.md0, seg2.md0, seg2.md1, outer seg2.md1)
ANCHORS = [("i0", 0), ("i0", 2), ("i0", 4), ("i1", 4)]


def load_sample(pattern):
    import awkward as ak
    import uproot
    files = sorted(glob.glob(pattern))
    assert files, f"no files for {pattern}"
    t4b = ["t4_isFake", "t4_sim_vxy", "t4_pt", "t4_pMatched", "t4_innerRadius", "t4_outerRadius",
           "t4_t3_idx0", "t4_t3_idx1", "t4_promptScore", "t4_displacedScore", "t4_fakeScore"] + \
          [f"t4_t3_{s}Score{i}" for i in (1, 2) for s in ("fake", "prompt", "displaced")] + \
          [f"t4x_{n}" for n in tr.PAIRX]
    t3b = [f"t4_t3_{h}_{p}" for h in (0, 2, 4) for p in ("eta", "phi", "z", "r")]
    cols, prov = [], []
    for ic, fn in enumerate(files):
        done = fn + ".done"
        prov.append(open(done).read().strip() if os.path.exists(done) else "NO .done FILE")
        a = uproot.open(fn)["tree"].arrays(t4b + t3b)
        n = ak.num(a["t4_pt"])
        idx = {"i0": a["t4_t3_idx0"], "i1": a["t4_t3_idx1"]}
        H = {}
        for k, (which, slot) in enumerate(ANCHORS):
            for p in ("eta", "phi", "z", "r"):
                H[(k, p)] = ak.to_numpy(ak.flatten(a[f"t4_t3_{slot}_{p}"][idx[which]])).astype(np.float64)
        # outer T3 starts at the inner T3's second MD: outer slot 0 == inner slot 2
        ok = np.isclose(ak.to_numpy(ak.flatten(a["t4_t3_0_r"][idx["i1"]])), H[(1, "r")], atol=1e-4)
        assert ok.mean() > 0.999, f"T4/T3 index alignment broken in {fn}: {ok.mean():.4f}"
        f = {k: ak.to_numpy(ak.flatten(a[k])) for k in t4b}
        evt = np.repeat(np.arange(len(n)) + ic * 100000, ak.to_numpy(n))
        cols.append((H, f, evt))
        tr.log(f"  {os.path.basename(fn)}: {len(evt)} T4s, {len(n)} events")
    H = {k: np.concatenate([c[0][k] for c in cols]) for k in cols[0][0]}
    f = {k: np.concatenate([c[1][k] for c in cols]) for k in cols[0][1]}
    return H, f, np.concatenate([c[2] for c in cols]), prov


def build_features(H, f):
    return tr.build_features(H, f, "t4", RADII)


def parity(X, f, header):
    """The current T4 DNN (header, SHIPPED inputs) on the rebuilt features must reproduce the written softmax outputs."""
    p = tr.softmax_mlp(np.stack([X[n] for n in SHIPPED], axis=1), tr.read_header_mlp(header))
    old = np.stack([f["t4_fakeScore"], f["t4_promptScore"], f["t4_displacedScore"]], axis=1)
    d = np.abs(p - old).max(axis=1)
    fin = np.isfinite(d)
    return float(d[fin].max()), float((d[fin] < 1e-4).mean())


T4 = types.SimpleNamespace(PREFIX="t4_", GROUPS=GROUPS, load_sample=load_sample, build_features=build_features,
                           parity=parity, WEIGHTS="T4NeuralNetworkWeights.h")

if __name__ == "__main__":
    tr.main(T4)
