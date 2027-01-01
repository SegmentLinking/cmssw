#!/usr/bin/env python3
"""Working points and weights header of a pixel link network trained by train_pixel_link_DNN.py.

Working points (kWp_pT3 / kWp_pT5 in namespace pt3dnn of interface/alpaka/Common.h): per cell of the common DNN layout
of the T3, T4 and T5 networks (seed pT above 5 GeV or not x seed |eta| in bins of dnn::kEtaSize, the last bin also above
2.5; cell() = passWP of src/alpaka/NeuralNetwork.h), the logit at the (1 - r) quantile of the TRUE PROMPT rows (label 1,
pLS sim vxy < 2.5 cm) of the calibration part of the offline FIT rows (the 20 % of the FIT events held out of the
gradient, drawn with the split seed of the model; every row has passed the link pre-gate); a cell without such rows is
an error. pT3 table at retention --r3, pT5 table at --r5. Printed: the tables. With --export OUT also:
  OUT_pT3NeuralNetworkWeights.h  the weights header (standardisation folded into layer 1, clip bounds of the
    training), and
  OUT_kWp.h                      the two tables with their comments, for install_pixel_link_WP.py.
  python3 wp_pixel_link_DNN.py WORK WORK/models/pixel_link.pt --export WORK/export/pixel_link"""

import argparse
import hashlib
import importlib.util
import os
import textwrap

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("tr", os.path.join(HERE, "train_pixel_link_DNN.py"))
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)

N_PT, N_ETA, ETA_SIZE = 2, 10, 0.25  # dnn::kPtBins, dnn::kEtaBins, dnn::kEtaSize of interface/alpaka/Common.h
ARRAYS = [
    "kClipLo",
    "kClipHi",
    "bias_layer1",
    "wgtT_layer1",
    "bias_layer2",
    "wgtT_layer2",
    "bias_output_layer",
    "wgtT_output_layer",
]
PROVENANCE = (
    "written by standalone/analysis/DNN/wp_pixel_link_DNN.py --export from the model of train_pixel_link_DNN.py "
    "(commands and settings in pixel_link_DNN.md); standardisation folded into layer 1"
)


def cell(pt, eta):
    """(pT bin, |eta| bin) of passWP in src/alpaka/NeuralNetwork.h, in float32 as on the device"""
    pt, abs_eta = np.asarray(pt, np.float32), np.abs(np.asarray(eta, np.float32))
    pt_bin = (pt > np.float32(5)).astype(np.int64)
    eta_bin = np.where(abs_eta > np.float32(2.5), N_ETA - 1, (abs_eta / np.float32(ETA_SIZE)).astype(np.int64))
    return pt_bin, eta_bin


def table(logits, pt, eta, retention):
    tab = np.zeros((N_PT, N_ETA))
    pt_bin, eta_bin = cell(pt, eta)
    for pt_idx in range(N_PT):
        for eta_idx in range(N_ETA):
            sel = (pt_bin == pt_idx) & (eta_bin == eta_idx)
            if not sel.any():
                raise ValueError(f"no calibration rows in cell (pT bin {pt_idx}, |eta| bin {eta_idx})")
            tab[pt_idx, eta_idx] = float(np.quantile(logits[sel], 1 - retention))
    return tab


def tables(work, model, r3, r5):
    split_seed = torch.load(model, map_location="cpu", weights_only=False)["meta"]["args"]["split_seed"]
    rows = {use: tr.load_rows(work, "fit", "off", use) for use in tr.USES}
    cal = tr.calib_masks({use: tr.event_key(data, "off") for use, data in rows.items()}, split_seed)
    res = {}
    for use, data in rows.items():
        logits = tr.model_logits(model, data)
        true_prompt = (data["label"] > 0.5) & (data["sim_vxy"] < 2.5) & cal[use]
        pt = 10 ** data["u0"].astype(np.float64) / tr.KR1GEV
        res[use] = table(logits[true_prompt], pt[true_prompt], data["u2"][true_prompt], r3 if use == "pt3" else r5)
    return res["pt3"], res["pt5"]


def fmt(v):
    """float32 literal of a header weight or clip bound (shortest round-trip form)"""
    assert np.isfinite(v), v
    return repr(float(np.float32(v))) + "f"


def lit(v):
    """float literal of a working point: 7 significant digits, always with a '.' or an exponent"""
    assert np.isfinite(v), v
    t = f"{v:.7g}"
    return t + ("f" if any(c in t for c in ".e") else ".0f")


def lit_list(values):
    return "{" + ", ".join(lit(v) for v in values) + "}"


def write_header(path, names, lo, hi, W1, b1, W2, b2, W3, b3):
    nin, nh = W1.shape
    vec = lambda a: "{" + ", ".join(fmt(v) for v in a) + "}"
    mat = lambda m: "{" + ", ".join(vec(r) for r in m) + "}"
    L = [
        "#ifndef RecoTracker_LSTCore_src_alpaka_pT3NeuralNetworkWeights_h",
        "#define RecoTracker_LSTCore_src_alpaka_pT3NeuralNetworkWeights_h",
        "",
        "#include <alpaka/alpaka.hpp>",
        "",
        '#include "FWCore/Utilities/interface/HostDeviceConstant.h"',
        "",
        "namespace ALPAKA_ACCELERATOR_NAMESPACE::lst::dnn::pt3dnn {",
    ]
    for text in (PROVENANCE, f"inputs in order: {', '.join(names)}"):  # comments wrapped at the 120-column limit
        L += [f"  // {line}" for line in textwrap.wrap(text, width=120 - len("  // "))]
    L += [
        f"  constexpr unsigned int kInputFeatures = {nin};",
        f"  constexpr unsigned int kHiddenFeatures = {nh};",
        f"  HOST_DEVICE_CONSTANT float kClipLo[kInputFeatures] = {vec(lo)};",
        f"  HOST_DEVICE_CONSTANT float kClipHi[kInputFeatures] = {vec(hi)};",
        f"  HOST_DEVICE_CONSTANT float bias_layer1[kHiddenFeatures] = {vec(b1)};",
        f"  HOST_DEVICE_CONSTANT float wgtT_layer1[kInputFeatures][kHiddenFeatures] = {mat(W1)};",
        f"  HOST_DEVICE_CONSTANT float bias_layer2[kHiddenFeatures] = {vec(b2)};",
        f"  HOST_DEVICE_CONSTANT float wgtT_layer2[kHiddenFeatures][kHiddenFeatures] = {mat(W2)};",
        f"  HOST_DEVICE_CONSTANT float bias_output_layer[1] = {vec(b3)};",
        f"  HOST_DEVICE_CONSTANT float wgtT_output_layer[kHiddenFeatures][1] = {mat(W3)};",
        "}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::lst::dnn::pt3dnn",
        "",
        "#endif",
        "",
    ]
    open(path, "w").write("\n".join(L))


def read_header(path):
    import re

    s = open(path).read()
    out = {}
    for name in ARRAYS:
        m = re.search(r"HOST_DEVICE_CONSTANT float " + name + r"(\[[^\]]*\])+\s*=\s*\{(.*?)\};", s, re.S)
        vals = [float(v.rstrip("f")) for v in re.findall(r"[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?f?", m.group(2))]
        out[name] = np.array(vals, dtype=np.float32)
    nin, nh = len(out["kClipLo"]), len(out["bias_layer1"])
    out["wgtT_layer1"] = out["wgtT_layer1"].reshape(nin, nh)
    out["wgtT_layer2"] = out["wgtT_layer2"].reshape(nh, nh)
    out["wgtT_output_layer"] = out["wgtT_output_layer"].reshape(nh, 1)
    return out


def header_logit(x, h):
    """float32 forward pass as on the device: a non-finite input maps to kClipLo, then the clip"""
    x = x.astype(np.float32)
    x = np.where(np.isfinite(x) & (x >= h["kClipLo"]), x, h["kClipLo"])
    x = np.where(x <= h["kClipHi"], x, h["kClipHi"])
    a = np.maximum(x @ h["wgtT_layer1"] + h["bias_layer1"], 0)
    a = np.maximum(a @ h["wgtT_layer2"] + h["bias_layer2"], 0)
    return (a @ h["wgtT_output_layer"] + h["bias_output_layer"])[:, 0]


def export(work, model, out, t3, t5, r3, r5):
    m = torch.load(model, map_location="cpu", weights_only=False)
    me = m["meta"]
    st = {k: tr.to_np(v).astype(np.float64) for k, v in m["state"].items()}
    mu, sd = np.array(me["mu"]), np.array(me["sd"])
    W1, b1 = st["0.weight"], st["0.bias"]
    hdr = f"{out}_pT3NeuralNetworkWeights.h"
    write_header(
        hdr,
        me["names"],
        np.array(me["lo"]),
        np.array(me["hi"]),
        (W1 / sd[None, :]).T,
        b1 - W1 @ (mu / sd),
        st["2.weight"].T,
        st["2.bias"],
        st["4.weight"].T,
        st["4.bias"],
    )
    rows = lambda t: "{" + ", ".join(lit_list(row) for row in t) + "}"
    comment = (
        "      // keeps {} of the true prompt pLS-{} links per bin, written by "
        "standalone/analysis/DNN/wp_pixel_link_DNN.py\n"
    )
    open(f"{out}_kWp.h", "w").write(
        comment.format(f"{r3:g}", "T3")
        + f"      HOST_DEVICE_CONSTANT float kWp_pT3[kPtBins][kEtaBins] = {rows(t3)};\n"
        + comment.format(f"{r5:g}", "T5")
        + f"      HOST_DEVICE_CONSTANT float kWp_pT5[kPtBins][kEtaBins] = {rows(t5)};\n"
    )
    # check: the folded float32 header against torch on offline FIT rows
    d = tr.load_rows(work, "fit", "off", "pt5")
    X = tr.inputs(d)[:100000]
    zh = header_logit(X, read_header(hdr))
    zt = tr.model_logits(model, {f"u{i}": X[:, i] for i in range(len(tr.NAMES))})
    print(
        f"header vs torch on {len(X)} FIT rows: max |dlogit| {np.abs(zh - zt).max():.3g}; model md5 "
        f"{hashlib.md5(open(model, 'rb').read()).hexdigest()} (epoch {me['best_epoch']}); "
        f"tables r3 {r3} r5 {r5}"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work")
    ap.add_argument("model")
    ap.add_argument("--r3", type=float, default=0.8, help="retention of the pT3 table")
    ap.add_argument("--r5", type=float, default=0.98, help="retention of the pT5 table")
    ap.add_argument("--export", metavar="OUT", help="write OUT_pT3NeuralNetworkWeights.h and OUT_kWp.h")
    ap.add_argument("--threads", type=int, default=8, help="torch threads of the logits behind the tables")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t3, t5 = tables(a.work, a.model, a.r3, a.r5)
    print("kWp_pT3", np.round(t3, 4).tolist())
    print("kWp_pT5", np.round(t5, 4).tolist())
    if a.export:
        os.makedirs(os.path.dirname(os.path.abspath(a.export)), exist_ok=True)
        export(a.work, a.model, a.export, t3, t5, a.r3, a.r5)


if __name__ == "__main__":
    main()
