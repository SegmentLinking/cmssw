#!/usr/bin/env python3
"""Working point and weights header for a T5 DNN trained by train_T5_DNN.py.

The T5 creation cut (t5dnn::runInference) is one per-bin table on 1 - P(fake): pass = 1 - P(fake) > kWp[pt][eta],
pt bin = (innerRadius * k2Rinv1GeVf * 2 > 5 GeV), eta bin = 0.25-wide on |eta| of the first anchor hit (last bin open).
At equal fake retention this beat separate prompt/displaced tables (an OR spends the fake budget on displaced). The
tables are derived on the held-out (val + test) events of the training split:
  * retention r keeps the fraction r of FULLY matched (pMatched > 0.95) T5s of the reference sample per bin;
  * fakes<x>: x times a target of fakes per bin, all samples together (ttbar alone has few fakes above 5 GeV and says
    little about jets). The target is the one recorded in T5_DNN_WP_tables.md, or it is measured: in ntuples of the
    same events made by another version, its T5 cut on (--ref-run), or as what the T5 DNN of the training samples lets
    pass (--targets samples: their scores, the cut in --common-h). The shipped table is fakes1.0.
The choice is made on the deployed efficiency / fake / duplicate rates; the kept fractions printed here orient only.

Printed per sample: kept fraction of fakes / prompt / displaced bands for the current table (t5_dnnScore vs kWp in
Common.h) and for each new table. --export writes <out>_T5NeuralNetworkWeights.h (standardisation folded into
layer 1) and <out>_kWp.h; install both with install_T5_WP.py.
  python3 wp_T5_DNN.py --model models/t5dnn_sel.pt --out wp/sel.json --export fakes1.0
"""
import argparse
import glob
import importlib.util
import json
import os
import re

import numpy as np

K2RINV1GEV2 = 2.99792458e-3 * 3.8  # k2Rinv1GeVf * 2
ETA_SIZE, NETA = 0.25, 10
VXY_BANDS = [(1.0, 5.0), (5.0, 25.0), (25.0, 1e9)]
HERE = os.path.dirname(os.path.abspath(__file__))
COMMON_H = os.path.join(HERE, "../../../interface/alpaka/Common.h")
spec = importlib.util.spec_from_file_location("tr", os.path.join(HERE, "train_T5_DNN.py"))
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)


def bins(pt, eta):
    return (pt > 5.0).astype(int), np.minimum((np.abs(eta) / ETA_SIZE).astype(int), NETA - 1)


def table(p, sel, ptb, etab, ret):
    """Per-bin threshold keeping fraction ret of the selected rows (counts returned for the record)."""
    wp, n = np.zeros((2, NETA)), np.zeros((2, NETA), int)
    for i in range(2):
        for j in range(NETA):
            m = sel & (ptb == i) & (etab == j)
            n[i, j] = m.sum()
            wp[i, j] = np.quantile(p[m], 1.0 - ret) if n[i, j] else 0.0
    return wp, n


def table_at_fakes(p, fake, ptb, etab, target):
    """Per-bin threshold that target (per bin) of the fake rows pass: 0, no cut, if there are not more of them."""
    wp, n = np.zeros((2, NETA)), np.zeros((2, NETA), int)
    for i in range(2):
        for j in range(NETA):
            v = np.sort(p[fake & (ptb == i) & (etab == j)])[::-1]
            n[i, j] = min(int(target[i][j]), len(v))
            wp[i, j] = v[n[i, j]] if n[i, j] < len(v) else 0.0
    return wp, n


def count_bins(sel, ptb, etab):
    return np.array([[(sel & (ptb == i) & (etab == j)).sum() for j in range(NETA)] for i in range(2)])


def fingerprints(pattern):
    """Event id of load_sample -> fingerprint of the simulated tracks (runs with several streams change the order)."""
    import uproot
    return {i + ic * 100000: (len(x),) + tuple(np.round(np.array(x[:3].tolist()), 4))
            for ic, fn in enumerate(sorted(glob.glob(pattern)))
            for i, x in enumerate(uproot.open(fn)["tree"]["sim_pt"].array())}


def common_events(pattern, events, ref_pattern):
    """The ids among events that the reference run has too, and the ids of these events in the reference run."""
    new, ref = fingerprints(pattern), {v: k for k, v in fingerprints(ref_pattern).items()}
    both = [e for e in events if new[e] in ref]
    return np.array(both), np.array([ref[new[e]] for e in both])


def current_table(common_h, ns="t5dnn"):
    blk = open(common_h).read()
    blk = blk[blk.index("namespace " + ns):]
    m = re.search(r"kWp\[kPtBins\]\[kEtaBins\]\s*=\s*\{(.*?)\};", blk, re.S)
    return np.array([float(v) for v in re.findall(r"-?[0-9]*\.?[0-9]+", m.group(1))]).reshape(2, NETA)


def recorded_counts(md, key):
    """The counts per bin that write_md recorded for a table or a target."""
    line = re.search(r"kept per bin: (.*)", open(md).read().split(f"### {key}\n")[1])[1]
    return np.array([[int(n) for n in r.split(",")] for r in line.split(" / ")])


def write_md(res, path, title, cut_text, keys, fmt=".4f", counted="Rows per bin (the statistics of the threshold)"):
    """Markdown record of a WP derivation: every table (paste-ready kWp, per-bin row counts) and the held-out kept
    fractions of every rule (current cut and each table) per sample."""
    L = [f"# {title}", "", f"Model: `{res['model']}`", "", cut_text, "",
         "Bins: pt bin 0 = pt < 5 GeV, 1 = pt > 5 GeV; eta bins of 0.25 in |eta| of the first anchor hit (last open).",
         "", "## Held-out kept fractions (kept/total)", ""]
    for smp, R in res["samples"].items():
        cls = list(next(iter(R.values())).keys())
        L += [f"### {smp}", "", "| rule | " + " | ".join(cls) + " |", "|---" * (len(cls) + 1) + "|"]
        for rule, d in R.items():
            L.append(f"| {rule} | " + " | ".join(f"{d[c][0] / max(d[c][1], 1):.4f}" for c in cls) + " |")
        L.append("")
    for k, t in res.get("targets", {}).items():
        L += [f"### {k}", "", "kept per bin: " + " / ".join(",".join(str(int(x)) for x in r) for r in t), ""]
    L += ["## Tables", ""]
    for k in keys:
        t = res["tables"][k]
        rows = ",\n    ".join("{" + ", ".join(f"{x:{fmt}}f" for x in r) + "}" for r in t["wp"])
        label = "Fakes kept per bin" if k.startswith("fakes") else counted
        L += [f"### {k}", "", "```cpp", f"HOST_DEVICE_CONSTANT float kWp[kPtBins][kEtaBins] = {{\n    {rows}}};", "```",
              "", label + ": " +
              " / ".join(",".join(str(int(x)) for x in r) for r in t["n"]), ""]
    open(path, "w").write("\n".join(L))


def write_header(ck, path, obj):
    """Weights header <obj>NeuralNetworkWeights.h with the standardisation folded into layer 1:
    W1 (x - mu) / sd + b1 = (W1 / sd) x + (b1 - W1 mu / sd)."""
    sdict, mu, sd = ck["state_dict"], np.array(ck["mean"]), np.array(ck["std"])
    W1, b1 = np.array(sdict["0.weight"].double().tolist()), np.array(sdict["0.bias"].double().tolist())
    L = [(W1 / sd, b1 - (W1 * (mu / sd)).sum(axis=1))] + \
        [(np.array(sdict[f"{i}.weight"].double().tolist()), np.array(sdict[f"{i}.bias"].double().tolist()))
         for i in (2, 4)]

    def carr(v):
        return ", ".join(f"{x:#.8g}f" for x in v)
    nin, nh = len(ck["feature_names"]), ck["arch"][1]
    guard, ns = f"RecoTracker_LSTCore_src_alpaka_{obj}NeuralNetworkWeights_h", f"{obj.lower()}dnn"
    out = [f"#ifndef {guard}", f"#define {guard}", "", "#include <alpaka/alpaka.hpp>", "",
           "#include \"FWCore/Utilities/interface/HostDeviceConstant.h\"", "",
           f"namespace ALPAKA_ACCELERATOR_NAMESPACE::lst::dnn::{ns} {{"]
    for nmL, (W, b), (i, o) in zip(("layer1", "layer2", "output_layer"), L, ((nin, nh), (nh, nh), (nh, 3))):
        out.append(f"  HOST_DEVICE_CONSTANT float bias_{nmL}[{o}] = {{{carr(b)}}};")
        out.append(f"  HOST_DEVICE_CONSTANT float wgtT_{nmL}[{i}][{o}] = {{")
        out += [f"      {{{carr(row)}}}," for row in W.T]
        out.append("  };")
    out += [f"}}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst::dnn::{ns}", "", "#endif", ""]
    open(path, "w").write("\n".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--retention", type=float, nargs="+", default=[0.9, 0.93, 0.95, 0.97, 0.98, 0.99])
    ap.add_argument("--ref-run", action="append", default=[], help="NAME=glob, ntuples of the reference version")
    ap.add_argument("--targets", default=os.path.join(HERE, "T5_DNN_WP_tables.md"),
                    help="record with the target fakes per bin, or samples: count those of the T5 DNN of the samples")
    ap.add_argument("--fakes", type=float, nargs="+", default=[1.2, 1.0, 0.8], help="times the reference fakes")
    ap.add_argument("--common-h", default=COMMON_H, help="the Common.h with the cut of the T5 DNN of the samples")
    ap.add_argument("--export", help="write the weights header + this kWp table, e.g. 0.95 or fakes1.0")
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
    cur = current_table(a.common_h)
    split = targs["vxy_split"]
    res, tabs, kept, target = dict(model=a.model, retention=a.retention, samples={}), {}, {}, 0
    for nm, pat in labs.items():  # same order and rng draws as the training split
        H, f, evt, _ = tr.load_sample(pat)
        ev = np.unique(evt)
        perm = rng.permutation(ev)
        held_ev = perm[int(0.6 * len(ev)):]
        if nm in refs:
            held_ev, ref_ev = common_events(pat, held_ev, refs[nm])
        held = np.isin(evt, held_ev)
        X = tr.build_features(H, f)
        Xm = np.stack([X[n] for n in names], axis=1)
        g = held & np.isfinite(Xm).all(axis=1)
        with torch.no_grad():
            p = np.array(torch.softmax(model(torch.tensor(np.ascontiguousarray(((Xm[g] - mu) / sd).astype(np.float32)))),
                                       dim=1).tolist())
        score = 1.0 - p[:, 0]
        ptb, eb = bins(f["t5_innerRadius"][g] * K2RINV1GEV2, H[(0, "eta")][g])
        vxy, fake, full = f["t5_sim_vxy"][g], f["t5_isFake"][g] == 1, f["t5_pMatched"][g] > 0.95

        def classes_of(fake, vxy):
            c = {"fake": fake, "prompt": ~fake & (vxy < split)}
            return c | {f"disp{lo:g}-{hi:g}": ~fake & (vxy >= lo) & (vxy < hi) for lo, hi in VXY_BANDS}
        classes, R = classes_of(fake, vxy), {}
        if nm in refs:
            Hr, fr, evr, _ = tr.load_sample(refs[nm])
            m, fake_r = np.isin(evr, ref_ev), fr["t5_isFake"] == 1
            R["reference"] = {c: [int((k & m).sum()), int(classes[c].sum())]
                              for c, k in classes_of(fake_r, fr["t5_sim_vxy"]).items()}
            target = target + count_bins(fake_r & m, *bins(fr["t5_innerRadius"] * K2RINV1GEV2, Hr[(0, "eta")]))
        if nm == targs["ref"]:
            for r in a.retention:
                tabs[str(r)] = dict(zip(("wp", "n"), table(score, full, ptb, eb, r)))
        kept[nm] = (score, ptb, eb, fake, f["t5_dnnScore"][g] > cur[ptb, eb], classes, R)
    assert not refs or set(refs) == set(labs), "a reference run is needed for every sample"
    score, ptb, eb, fake, cur_pass = (np.concatenate(c) for c in list(zip(*kept.values()))[:5])
    if not refs:
        measured = a.targets == "samples"
        target = count_bins(fake & cur_pass, ptb, eb) if measured else recorded_counts(a.targets, "fakes1.0")
    for x in a.fakes:
        tabs[f"fakes{x}"] = dict(zip(("wp", "n"), table_at_fakes(score, fake, ptb, eb, x * target)))
    for nm, (score, ptb, eb, fake, passes_cur, classes, R) in kept.items():
        passes = {"current": passes_cur}
        passes.update({f"new_{r}": score > t["wp"][ptb, eb] for r, t in tabs.items()})
        R.update({k: {c: [int((ps & m).sum()), int(m.sum())] for c, m in classes.items()} for k, ps in passes.items()})
        res["samples"][nm] = R
        print(f"== {nm} held-out T5s {len(score)}: kept fraction")
        print(f"{'':12s}" + "".join(f"{c:>14s}" for c in classes))
        for k, d in R.items():
            print(f"{k:12s}" + "".join(f"{d[c][0] / max(d[c][1], 1):14.4f}" for c in classes))
    res["tables"] = {str(k): {kk: np.asarray(vv).tolist() for kk, vv in v.items()} for k, v in tabs.items()}
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out)
    if a.md:
        write_md(res, a.md, "T5 DNN working points",
                 "Cut: pass = 1 - P(fake) > kWp[pt][eta]; a table with retention r keeps the fraction r of fully "
                 "matched (pMatched > 0.95, i.e. all 10 hits from one simulated particle) T5s per bin; a table "
                 "fakes<x> lets x times the target number of fakes pass per bin, ttbar and QCD together. "
                 + ("Row reference: the T5s of the reference run in the same events, as a fraction of all T5s without "
                    "the cut. " if refs else "") + "The fake column uses the standard 75% matching (t5_isFake).",
                 list(tabs))
        print("wrote", a.md)
    if a.export:
        base = os.path.splitext(a.out)[0]
        write_header(ck, base + "_T5NeuralNetworkWeights.h", "T5")
        t = tabs[a.export]["wp"]
        rows = ",\n          ".join("{" + ", ".join(f"{x:.4f}f" for x in t[i]) + "}" for i in range(2))
        open(base + "_kWp.h", "w").write(
            f"      // smallest prompt + displaced score of a T5, per bin\n"
            f"      HOST_DEVICE_CONSTANT float kWp[kPtBins][kEtaBins] = {{\n          {rows}}};\n")
        print("wrote", base + "_T5NeuralNetworkWeights.h and", base + "_kWp.h; inputs in order:", names)


if __name__ == "__main__":
    main()
