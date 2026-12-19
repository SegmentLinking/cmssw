#!/usr/bin/env python3
"""Working points and weights header of a pixel link network trained by train_pixel_link_DNN.py.

Working points (kWp_pT3 / kWp_pT5 in namespace pt3dnn of interface/alpaka/Common.h): per cell of seed pT (edges 2, 5,
10, 25, 50 GeV) x seed |eta| (edges 1.1, 1.7), the logit at the (1 - r) quantile of the TRUE PROMPT rows (label 1, pLS
sim vxy < 2.5 cm) of the calibration part of the offline FIT rows (the 20 % of the FIT events held out of the
gradient; every row has passed the link pre-gate); a cell with fewer than 200 rows or 100 particles copies the cell
below it in pT. pT3 table at retention
--r3, its lowest-pT barrel cell at --z4; pT5 table at --r5. Printed: the tables. With --export OUT also:
  OUT_pT3NeuralNetworkWeights.h  the weights header (standardisation folded into layer 1, clip bounds of the
    training), and
  OUT_kWp.h                      the two tables with their comment, for install_pixel_link_WP.py.
  python3 wp_pixel_link_DNN.py WORK models/pixel_link.pt --export export/pixel_link"""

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

PT = [2.0, 5.0, 10.0, 25.0, 50.0]  # kLinkPtEdges
ETA = [1.1, 1.7]  # kLinkEtaEdges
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


def table(z, pt, eta, part, r):
    tab = np.zeros((len(PT) + 1, len(ETA) + 1))
    ib = np.searchsorted(PT, pt, side="right")
    jb = np.searchsorted(ETA, np.abs(eta), side="right")
    for j in range(len(ETA) + 1):
        for i in range(len(PT) + 1):
            m = (ib == i) & (jb == j)
            n, npart = int(m.sum()), len(np.unique(part[m]))
            if (n < 200 or npart < 100) and i > 0:
                tab[i, j] = tab[i - 1, j]
            elif n == 0:
                tab[i, j] = 0.0
            else:
                tab[i, j] = float(np.quantile(z[m], 1 - r))
    return tab


def tables(work, model, r3, r5, z4):
    res = {}
    for use in ("pt3", "pt5"):
        d = tr.load_rows(work, "fit", "off", use)
        z = tr.model_logits(model, d)
        tp = (d["label"] > 0.5) & (d["sim_vxy"] < 2.5) & tr.calib_mask(tr.event_key(d, "off"))
        pt = 10 ** d["u0"].astype(np.float64) / tr.KR1GEV
        part = (d["tag"].astype(np.int64) * 10**6 + d["entry"].astype(np.int64)) * 10**7 + d["pls_sim"].astype(np.int64)
        for r in (r3, z4) if use == "pt3" else (r5,):
            res[(use, r)] = table(z[tp], pt[tp], d["u2"][tp], part[tp], r)
    t3 = res[("pt3", r3)].copy()
    t3[0, 0] = res[("pt3", z4)][0, 0]
    return t3, res[("pt5", r5)]


def fmt(v):
    return repr(float(np.float32(v))) + "f"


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


def export(work, model, out, t3, t5, r3, r5, z4):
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
    rows = lambda t: "{" + ", ".join("{" + ", ".join(f"{v:.7g}f" for v in row) + "}" for row in t) + "}"
    comment = (
        "      // logit at the retention quantile of the true prompt links per cell (pT3 and pT5 at their own "
        "retentions, the\n"
        "      // lowest-pT barrel pT3 cell looser), written by standalone/analysis/DNN/wp_pixel_link_DNN.py\n"
    )
    open(f"{out}_kWp.h", "w").write(
        comment
        + f"      HOST_DEVICE_CONSTANT float kWp_pT3[kLinkPtBins][kLinkEtaBins] = {rows(t3)};\n"
        + f"      HOST_DEVICE_CONSTANT float kWp_pT5[kLinkPtBins][kLinkEtaBins] = {rows(t5)};\n"
    )
    # check: the folded float32 header against torch on offline FIT rows
    d = tr.load_rows(work, "fit", "off", "pt5")
    X = tr.inputs(d)[:100000]
    zh = header_logit(X, read_header(hdr))
    zt = tr.model_logits(model, {f"u{i}": X[:, i] for i in range(19)})
    print(
        f"header vs torch on {len(X)} FIT rows: max |dlogit| {np.abs(zh - zt).max():.3g}; model md5 "
        f"{hashlib.md5(open(model, 'rb').read()).hexdigest()} (epoch {me['best_epoch']}); "
        f"tables r3 {r3} z4 {z4} r5 {r5}"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work")
    ap.add_argument("model")
    ap.add_argument("--r3", type=float, default=0.8)
    ap.add_argument("--r5", type=float, default=0.98)
    ap.add_argument("--z4", type=float, default=0.85)
    ap.add_argument("--export", metavar="OUT", help="write OUT_pT3NeuralNetworkWeights.h and OUT_kWp.h")
    a = ap.parse_args()
    t3, t5 = tables(a.work, a.model, a.r3, a.r5, a.z4)
    print("kWp_pT3", np.round(t3, 4).tolist())
    print("kWp_pT5", np.round(t5, 4).tolist())
    if a.export:
        os.makedirs(os.path.dirname(os.path.abspath(a.export)), exist_ok=True)
        export(a.work, a.model, a.export, t3, t5, a.r3, a.r5, a.z4)


if __name__ == "__main__":
    main()
