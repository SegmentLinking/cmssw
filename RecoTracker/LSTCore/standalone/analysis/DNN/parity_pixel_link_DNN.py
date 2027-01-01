#!/usr/bin/env python3
"""C++ vs Python parity of an exported pixel link network.

The -d network-off build (pixel_link_DNN.md) with the exported header installed writes, for every pT3 and pT5, the C++
logit of its 19 C++ inputs (branches pT3x_linkLogit / pT5x_linkLogit, column logit_cpp of the extracted rows). Per use,
it is compared with the exported header evaluated in Python (float32, the device clip) and with the trained model
(torch) on the same inputs, and the rows whose C++ logit and Python header logit fall on different sides of their
working-point cell are counted.
  python3 parity_pixel_link_DNN.py WORK WORK/models/pixel_link.pt WORK/export/pixel_link TAG
(rows/tags/TAG.npz from train_pixel_link_DNN.py extract of that build's ntuple)."""

import argparse
import importlib.util
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tr, wp = load("train_pixel_link_DNN"), load("wp_pixel_link_DNN")
ap = argparse.ArgumentParser()
ap.add_argument("work")
ap.add_argument("model")
ap.add_argument("export", help="OUT of wp_pixel_link_DNN.py --export")
ap.add_argument("tag")
a = ap.parse_args()
z = np.load(f"{a.work}/rows/tags/{a.tag}.npz")
d = {c: z["X"][:, i] for i, c in enumerate(list(z["cols"]))}
U = tr.inputs(d)
zh = wp.header_logit(U, wp.read_header(f"{a.export}_pT3NeuralNetworkWeights.h"))
zt = tr.model_logits(a.model, d)
zc = d["logit_cpp"].astype(np.float64)
kwp = open(f"{a.export}_kWp.h").read()
tab = [  # the two C++ tables {{...}, ...} of the export, as arrays
    np.array(json.loads(re.sub(r"(\d)f", r"\1", m).replace("{", "[").replace("}", "]")))
    for m in (re.search(name + r"\[[^=]*= (\{.*?\});", kwp, re.S).group(1) for name in ("kWp_pT3", "kWp_pT5"))
]
pt_bin, eta_bin = wp.cell(10 ** d["u0"].astype(np.float64) / tr.KR1GEV, d["u2"])
cell = np.where(d["use"] == 0, tab[0][pt_bin, eta_bin], tab[1][pt_bin, eta_bin])
print(f"{a.tag}: rows {len(zc)}, events {len(np.unique(d['entry']))}; non-finite inputs {int((~np.isfinite(U)).sum())}")
for u in range(2):
    m = d["use"] == u
    if not m.any():
        continue
    dh, dt = np.abs(zc[m] - zh[m]), np.abs(zc[m] - zt[m])
    flip = int(((zc[m] > cell[m]) != (zh[m] > cell[m])).sum())
    print(
        f"  use {u}: rows {int(m.sum())}; C++ vs header max |d| {dh.max():.2e} "
        f"(rows > 1e-4: {int((dh > 1e-4).sum())}); C++ vs torch max |d| {dt.max():.2e}; "
        f"decisions at the cell differing C++ vs header: {flip}"
    )
