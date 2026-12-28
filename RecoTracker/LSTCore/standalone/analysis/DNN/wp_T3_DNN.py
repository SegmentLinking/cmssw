#!/usr/bin/env python3
"""Creation working point and weights header for a T3 DNN trained by train_T3_DNN.py.

The T3 creation cut (t3dnn::runInference) is one per-bin table on the true-T3 score:
pass = P(prompt) + P(displaced) > kWp[pt][eta], pt bin = (radius * k2Rinv1GeVf * 2 > 5 GeV), eta bin = 0.25-wide on
|eta| of the first anchor hit (last bin open).
A table with fake fraction x keeps, per bin, x times a target number of fakes in ttbar and QCD together, as for the T5
and the T4, derived on the held-out (val + test) events of the training split. The target is the one recorded in
T3_DNN_WP_tables.md, or with --targets samples the number that passes the T3 DNN of the training samples (their scores,
the cut in --common-h). The shipped table is 1.0.
--export writes <out>_T3NeuralNetworkWeights.h and <out>_kWp.h; install both with install_T3_WP.py.
  python3 wp_T3_DNN.py --model models/t3dnn_sel.pt --out wp/sel.json --export 1.0
"""
import argparse
import glob
import importlib.util
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


t3, wp5 = load("train_T3_DNN"), load("wp_T5_DNN")
VXY_BANDS = [(1.0, 5.0), (5.0, 25.0), (25.0, 1e9)]
MIN_PT = 0.9  # the efficiency denominator


def pass_current(common_h, scores, ptb, eb):
    """Decision of the T3 DNN that made the samples, with its kWp in common_h."""
    s = open(common_h).read()
    s = s[s.index("namespace t3dnn"):s.index("}  // namespace t3dnn")]
    b = re.search(r"kWp\[kPtBins\]\[kEtaBins\] = (\{.*?\});", s, re.S).group(1)
    kwp = np.array([float(v) for v in re.findall(r"[\d.e+-]+(?=f)", b)]).reshape(2, 10)
    return scores[:, 1] + scores[:, 2] > kwp[ptb, eb]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--fakes", type=float, nargs="+", default=[1.0, 0.9, 0.8, 0.7], help="times the target fakes")
    ap.add_argument("--targets", default=os.path.join(HERE, "T3_DNN_WP_tables.md"),
                    help="record with the target fakes per bin, or samples: count those of the T3 DNN of the samples")
    ap.add_argument("--common-h", default=wp5.COMMON_H, help="the Common.h with the cut of the T3 DNN of the samples")
    ap.add_argument("--export", type=float, help="write the weights header + the kWp table for this fake fraction")
    ap.add_argument("--out", required=True)
    ap.add_argument("--md", help="also write a markdown record of all tables and kept fractions")
    a = ap.parse_args()
    import torch
    ck = torch.load(a.model, map_location="cpu", weights_only=False)
    targs, names = ck["args"], ck["feature_names"]
    mu, sd = np.array(ck["mean"]), np.array(ck["std"])
    rng = np.random.default_rng(targs["seed"])
    model = torch.nn.Sequential(torch.nn.Linear(len(names), ck["arch"][1]), torch.nn.ReLU(),
                                torch.nn.Linear(ck["arch"][1], ck["arch"][2]), torch.nn.ReLU(),
                                torch.nn.Linear(ck["arch"][2], 3))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    res, tabs, held = dict(model=a.model, fakes=a.fakes, samples={}), {}, {}
    # same order and rng draws as the training split; the --displaced-only samples come last there and are not needed
    for nm, pat in (x.split("=", 1) for x in targs["lab"]):
        if nm in targs["displaced_only"]:
            continue
        rows = []
        for ic, fn in enumerate(sorted(glob.glob(pat))):
            H, f, evt, _ = t3.load_sample(fn)
            X = t3.build_features(H, f)
            Xm = np.stack([X[n] for n in names], axis=1)
            with torch.no_grad():
                p = torch.softmax(model(torch.tensor(((Xm - mu) / sd).astype(np.float32))), dim=1)
            ptb, eb = wp5.bins(f["t3_pt"], H[(0, "eta")])
            old = np.stack([f["t3_fakeScore"], f["t3_promptScore"], f["t3_displacedScore"]], axis=1)
            rows.append((evt + ic * 100000, np.isfinite(Xm).all(axis=1), np.array((p[:, 1] + p[:, 2]).tolist()),
                         ptb, eb, f["t3_sim_vxy"], f["t3_isFake"] == 1, f["t3_sim_pt"] > MIN_PT,
                         pass_current(a.common_h, old, ptb, eb)))
        evt, ok, *cols = (np.concatenate(c) for c in zip(*rows))
        ev = np.unique(evt)
        g = np.isin(evt, rng.permutation(ev)[int(0.6 * len(ev)):]) & ok
        held[nm] = [c[g] for c in cols]
    score, ptb, eb, _, fake, _, cur = (np.concatenate(c) for c in zip(*held.values()))
    measured = a.targets == "samples"
    target = wp5.count_bins(fake & cur, ptb, eb) if measured else wp5.recorded_counts(a.targets, "1.0")
    for x in a.fakes:
        tabs[x] = dict(zip(("wp", "n"), wp5.table_at_fakes(score, fake, ptb, eb, x * target)))
    for nm, (score, ptb, eb, vxy, fake, sig, cur) in held.items():
        classes = {"fake": fake, "prompt": ~fake & sig & (vxy < targs["vxy_split"])}
        classes.update({f"disp{lo:g}-{hi:g}": ~fake & sig & (vxy >= lo) & (vxy < hi) for lo, hi in VXY_BANDS})
        passes = {"current": cur}
        passes.update({f"new_{x}": score > tabs[x]["wp"][ptb, eb] for x in a.fakes})
        R = {k: {c: [int((ps & m).sum()), int(m.sum())] for c, m in classes.items()} for k, ps in passes.items()}
        res["samples"][nm] = R
        print(f"== {nm} held-out T3s {len(score)}: kept fraction")
        print(f"{'':12s}" + "".join(f"{c:>14s}" for c in classes))
        for k, d in R.items():
            print(f"{k:12s}" + "".join(f"{d[c][0] / max(d[c][1], 1):14.4f}" for c in classes))
    res["tables"] = {str(k): {kk: np.asarray(vv).tolist() for kk, vv in v.items()} for k, v in tabs.items()}
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out)
    if a.md:
        wp5.write_md(res, a.md, "T3 DNN working points",
                     "Cut: pass = P(prompt) + P(displaced) > kWp[pt][eta]; a table with fake fraction x keeps x times "
                     "the target number of fakes per bin in ttbar and QCD together. Row current: the T3 DNN and the cut "
                     "that the training samples were made with. The fake column uses the standard 75% matching "
                     "(t3_isFake). Held-out = val+test events of the training split (ttbar = pu, QCD jets = qcd), "
                     "un-selected T3 population (DNN cut off).", [str(float(x)) for x in a.fakes], ".2e",
                     "Fakes kept per bin")
        print("wrote", a.md)
    if a.export:
        base = os.path.splitext(a.out)[0]
        wp5.write_header(ck, base + "_T3NeuralNetworkWeights.h", "T3")
        rows = ",\n          ".join("{" + ", ".join(f"{x:.2e}f" for x in r) + "}" for r in tabs[a.export]["wp"])
        open(base + "_kWp.h", "w").write(
            f"      // smallest prompt + displaced score of a T3\n"
            f"      HOST_DEVICE_CONSTANT float kWp[kPtBins][kEtaBins] = {{\n          {rows}}};\n")
        print("wrote", base + "_T3NeuralNetworkWeights.h and", base + "_kWp.h; inputs in order:", names)


if __name__ == "__main__":
    main()
