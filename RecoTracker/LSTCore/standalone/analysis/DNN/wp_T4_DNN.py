#!/usr/bin/env python3
"""Working point and weights header for a T4 DNN trained by train_T4_DNN.py.

The T4 creation cut (t4dnn::runInference) is one per-bin table on P(displaced): pass = P(displaced) > kWp[pt][eta],
pt bin = ((Rin + Rout) * k2Rinv1GeVf > 5 GeV), eta bin = 0.25-wide on |eta| of the first anchor hit (last bin open).
The tables are derived on the held-out events (pdisp, pfake: of the reference sample) and the choice is made on the
deployed rates:
  * pdisp<r> keeps the fraction r of FULLY matched (pMatched > 0.95) displaced (vxy >= split) T4s per bin;
  * fakes<x>: per bin at most x times a target of fakes and at most x times a target of prompt (vxy < 0.1 cm) T4s, all
    samples together. A T4 of a prompt particle is a duplicate of its pixel track, above all where a layer is dead. Both
    targets are recorded in T4_DNN_WP_tables.md, or measured: in ntuples of the same events made by another version, its
    T4 cut on (--ref-run), or as what the T4 DNN of the training samples lets pass (--targets samples: their scores, the
    cut in --common-h). The shipped table is fakes1.0;
  * pfake<r> (1 - P(fake), all fully matched T4s) is printed for comparison only: more duplicates from prompt T4s.
Printed per sample: kept fraction of fakes / prompt / displaced bands for the current table (t4_displacedScore vs kWp)
and each new table. --export writes <out>_T4NeuralNetworkWeights.h (standardisation folded into layer 1) and
<out>_kWp.h; install both with install_T4_WP.py.
  python3 wp_T4_DNN.py --model models/t4dnn_sel.pt --out wp/t4sel.json --export fakes1.0
"""
import argparse
import importlib.util
import json
import os

import numpy as np

K2RINV1GEV = 2.99792458e-3 * 3.8 / 2  # k2Rinv1GeVf
VXY_BANDS = [(0.1, 1.0), (1.0, 5.0), (5.0, 25.0), (25.0, 1e9)]
TARGETS = ("Target: fake T4s", "Target: prompt T4s")
HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


t4, wp5 = load("train_T4_DNN"), load("wp_T5_DNN")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--retention", type=float, nargs="+", default=[0.8, 0.9, 0.95, 0.97, 0.98, 0.99])
    ap.add_argument("--ref-run", action="append", default=[], help="NAME=glob, ntuples of the reference version")
    ap.add_argument("--targets", default=os.path.join(HERE, "T4_DNN_WP_tables.md"),
                    help="record with both targets per bin, or samples: count those of the T4 DNN of the samples")
    ap.add_argument("--fakes", type=float, nargs="+", default=[1.2, 1.0, 0.8], help="times the targets")
    ap.add_argument("--common-h", default=wp5.COMMON_H, help="the Common.h with the cut of the T4 DNN of the samples")
    ap.add_argument("--export", help="table key to export, e.g. pdisp0.9 or fakes1.0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--md", help="also write a markdown record of all tables and kept fractions")
    a = ap.parse_args()
    import torch
    ck = torch.load(a.model, map_location="cpu", weights_only=False)
    targs, names = ck["args"], ck["feature_names"]
    mu, sd = np.array(ck["mean"]), np.array(ck["std"])
    labs, refs = dict(x.split("=", 1) for x in targs["lab"]), dict(x.split("=", 1) for x in a.ref_run)
    rng = np.random.default_rng(targs["seed"])
    model = torch.nn.Sequential(torch.nn.Linear(len(names), ck["arch"][1]), torch.nn.ReLU(),
                                torch.nn.Linear(ck["arch"][1], ck["arch"][2]), torch.nn.ReLU(),
                                torch.nn.Linear(ck["arch"][2], 3))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    cur = wp5.current_table(a.common_h, "t4dnn")
    split = targs["vxy_split"]
    res, tabs, kept, target = dict(model=a.model, retention=a.retention, samples={}), {}, {}, 0
    # same order and rng draws as the training split; the --displaced-only samples come last there and are not needed
    for nm, pat in labs.items():
        if nm in targs["displaced_only"]:
            continue
        H, f, evt, _ = t4.load_sample(pat)
        ev = np.unique(evt)
        perm = rng.permutation(ev)
        held_ev = perm[int(0.6 * len(ev)):]
        if nm in refs:
            held_ev, ref_ev = wp5.common_events(pat, held_ev, refs[nm])
        held = np.isin(evt, held_ev)
        X = t4.build_features(H, f)
        Xm = np.stack([X[n] for n in names], axis=1)
        g = held & np.isfinite(Xm).all(axis=1)
        with torch.no_grad():
            p = np.array(torch.softmax(model(torch.tensor(np.ascontiguousarray(((Xm[g] - mu) / sd).astype(np.float32)))),
                                       dim=1).tolist())
        ptb, eb = wp5.bins((f["t4_innerRadius"][g] + f["t4_outerRadius"][g]) * K2RINV1GEV, H[(0, "eta")][g])
        vxy, fake, full = f["t4_sim_vxy"][g], f["t4_isFake"][g] == 1, f["t4_pMatched"][g] > 0.95
        score = {"pfake": 1.0 - p[:, 0], "pdisp": p[:, 2], "fakes": p[:, 2]}

        def counts(fake, vxy, passes, ptb, eb):
            return np.array([wp5.count_bins(c & passes, ptb, eb) for c in (fake, ~fake & (vxy < 0.1))])

        def classes_of(fake, vxy):
            c = {"fake": fake, "prompt<0.1": ~fake & (vxy < 0.1)}
            return c | {f"disp{lo:g}-{hi:g}": ~fake & (vxy >= lo) & (vxy < hi) for lo, hi in VXY_BANDS}
        classes, R = classes_of(fake, vxy), {}
        if nm in refs:
            Hr, fr, evr, _ = t4.load_sample(refs[nm])
            m, fake_r = np.isin(evr, ref_ev), fr["t4_isFake"] == 1
            R["reference"] = {c: [int((k & m).sum()), int(classes[c].sum())]
                              for c, k in classes_of(fake_r, fr["t4_sim_vxy"]).items()}
            pt_r = (fr["t4_innerRadius"] + fr["t4_outerRadius"]) * K2RINV1GEV
            target = target + counts(fake_r, fr["t4_sim_vxy"], m, *wp5.bins(pt_r, Hr[(0, "eta")]))
        if nm == targs["ref"]:
            for r in a.retention:
                tabs[f"pdisp{r}"] = dict(zip(("wp", "n"), wp5.table(score["pdisp"], full & (vxy >= split), ptb, eb, r)))
                tabs[f"pfake{r}"] = dict(zip(("wp", "n"), wp5.table(score["pfake"], full, ptb, eb, r)))
        passes_cur = f["t4_displacedScore"][g] > cur[ptb, eb]
        if a.targets == "samples" and not refs:
            target = target + counts(fake, vxy, passes_cur, ptb, eb)
        kept[nm] = (p[:, 2], ptb, eb, fake, classes["prompt<0.1"], passes_cur, score, classes, R)
    assert not refs or set(refs) == set(kept), "a reference run is needed for every sample"
    if a.targets != "samples" and not refs:
        target = [wp5.recorded_counts(a.targets, key) for key in TARGETS]
    res["targets"] = {key: t.tolist() for key, t in zip(TARGETS, target)}
    pdisp, ptb, eb, fake, prompt = (np.concatenate(c) for c in list(zip(*kept.values()))[:5])
    for x in a.fakes:
        wp = np.maximum(*[wp5.table_at_fakes(pdisp, c, ptb, eb, x * t)[0] for c, t in zip((fake, prompt), target)])
        tabs[f"fakes{x}"] = dict(wp=wp, n=wp5.count_bins(fake & (pdisp > wp[ptb, eb]), ptb, eb))
    for nm, (pdisp, ptb, eb, fake, prompt, passes_cur, score, classes, R) in kept.items():
        passes = {"current": passes_cur}
        passes.update({k: score[k[:5]] > t["wp"][ptb, eb] for k, t in tabs.items()})
        R.update({k: {c: [int((ps & m).sum()), int(m.sum())] for c, m in classes.items()} for k, ps in passes.items()})
        res["samples"][nm] = R
        print(f"== {nm} held-out T4s {len(pdisp)}: kept fraction")
        print(f"{'':12s}" + "".join(f"{c:>14s}" for c in classes))
        for k, d in R.items():
            print(f"{k:12s}" + "".join(f"{d[c][0] / max(d[c][1], 1):14.4f}" for c in classes))
    res["tables"] = {k: {kk: np.asarray(vv).tolist() for kk, vv in v.items()} for k, v in tabs.items()}
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out)
    if a.md:
        wp5.write_md(res, a.md, "T4 DNN working points",
                     "Cut: pass = P(displaced) > kWp[pt][eta]; pdisp<r> keeps the fraction r of fully matched "
                     "(pMatched > 0.95, i.e. all 8 hits from one simulated particle) displaced (vxy >= 1 cm) T4s per "
                     "bin; pfake<r> (1 - P(fake), all fully matched T4s) is for comparison only; fakes<x> lets at most "
                     "x times the target of fakes and x times the target of prompt T4s (vxy < 0.1 cm) pass per bin, "
                     "ttbar and QCD together. Row current: the T4 DNN that made the training samples, with the cut "
                     "in --common-h. " + ("Row reference: the T4s of the reference run in the same events, as a "
                                          "fraction of all T4s without the cut. " if refs else "") +
                     "The fake column uses the standard 75% matching (t4_isFake).",
                     list(tabs))
        print("wrote", a.md)
    if a.export:
        assert a.export.startswith(("pdisp", "fakes")), "the C++ cut is on P(displaced)"
        base = os.path.splitext(a.out)[0]
        wp5.write_header(ck, base + "_T4NeuralNetworkWeights.h", "T4")
        t = tabs[a.export]["wp"]
        rows = ",\n          ".join("{" + ", ".join(f"{x:.4f}f" for x in t[i]) + "}" for i in range(2))
        open(base + "_kWp.h", "w").write(
            f"      // smallest displaced score of a T4, per bin\n"
            f"      HOST_DEVICE_CONSTANT float kWp[kPtBins][kEtaBins] = {{\n          {rows}}};\n")
        print("wrote", base + "_T4NeuralNetworkWeights.h and", base + "_kWp.h; inputs in order:", names)


if __name__ == "__main__":
    main()
