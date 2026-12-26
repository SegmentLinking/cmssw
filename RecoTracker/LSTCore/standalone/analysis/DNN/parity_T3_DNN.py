#!/usr/bin/env python3
"""C++ vs Python parity of the exported T3 DNN: the model evaluated on the T3 training-build ntuple (inputs from the
t3x_* branches) vs the softmax outputs written by a candidate -d build run on the same input events (--t3dnn).
T3s are matched per event by their three anchor hits. T3s that share all three anchors (same lower hits, other upper
hits) are ambiguous and left out in both files.
  python3 parity_T3_DNN.py --model models/t3dnn_sel.pt --train-file train.root --cand-file cand.root"""
import argparse
import importlib.util
import os
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("t3train", os.path.join(HERE, "train_T3_DNN.py"))
t3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t3)


def keys(fn, H, evt):
    """(event fingerprint, r and z of the three anchors); the event order of multi-stream runs is not fixed."""
    import uproot
    sp = uproot.open(fn)["tree"]["sim_pt"].array()
    finger = [(len(x),) + tuple(np.round(np.array(x[:3].tolist()), 4)) for x in sp]
    P = np.stack([H[(i, p)] for i in range(3) for p in ("r", "z")] + [H[(0, "phi")], H[(2, "phi")]], axis=1)
    return [(finger[e],) + tuple(p) for e, p in zip(evt, np.round(P, 4).tolist())]


def unique_only(k, v):
    count = Counter(k)
    return {a: b for a, b in zip(k, v) if count[a] == 1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train-file", required=True)
    ap.add_argument("--cand-file", required=True)
    a = ap.parse_args()
    import torch
    ck = torch.load(a.model, map_location="cpu", weights_only=False)
    names, mu, sd = ck["feature_names"], np.array(ck["mean"]), np.array(ck["std"])
    model = torch.nn.Sequential(torch.nn.Linear(len(names), ck["arch"][1]), torch.nn.ReLU(),
                                torch.nn.Linear(ck["arch"][1], ck["arch"][2]), torch.nn.ReLU(),
                                torch.nn.Linear(ck["arch"][2], 3))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    H, f, evt, _ = t3.load_sample(a.cand_file)
    cand = unique_only(keys(a.cand_file, H, evt),
                       np.stack([f["t3_fakeScore"], f["t3_promptScore"], f["t3_displacedScore"]], axis=1))
    n_cand = len(evt)
    H, f, evt, _ = t3.load_sample(a.train_file)
    X = t3.build_features(H, f)
    Xm = np.stack([X[n] for n in names], axis=1)
    with torch.no_grad():
        p = torch.softmax(model(torch.tensor(np.ascontiguousarray(((Xm - mu) / sd).astype(np.float32)))), dim=1)
    py = unique_only(keys(a.train_file, H, evt), np.array(p.tolist()))
    common = [k for k in cand if k in py]
    print(f"candidate T3s {n_cand} ({len(cand)} unambiguous), training-file T3s {len(evt)} ({len(py)} unambiguous), "
          f"matched {len(common)}")
    assert common
    d = np.array([np.abs(cand[k] - py[k]).max() for k in common])
    fin = np.isfinite(d)
    print(f"|C++ - python| (max over the three scores): max {d[fin].max():.2e}, "
          f"frac < 1e-4 {np.mean(d[fin] < 1e-4):.6f}, "
          f"frac < 1e-3 {np.mean(d[fin] < 1e-3):.6f}, non-finite {(~fin).sum()}")


if __name__ == "__main__":
    main()
