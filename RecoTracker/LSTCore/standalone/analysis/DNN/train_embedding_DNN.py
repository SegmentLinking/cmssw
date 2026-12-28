#!/usr/bin/env python3
"""Train the embeddings of T5s and pixel seeds (namespaces t5embdnn and plsembdnn): the distance of two objects in the
embedding space is small if they come from the same particle.

Samples: README.md, made with every cut on and the branches of T5s and pixel seeds (--t5 --t5dnn --pls).
Pairs: T5-T5 and seed-T5 with dR^2 < 0.02, up to 1000 of the same and 1000 of different particles per event. Pairs with
a displaced T5 weigh five times as much. Loss: contrastive, margin 1.
Two cuts on the distance belong to the weights, chosen on the held-out events and written with them into Common.h by
--install:
  plsembdnn::kWP, a seed next to a T5 is a duplicate below it: 95 % of the seed-T5 pairs of different particles lie
    above, in every bin of |eta|
  t5embdnn::kMaxDuplicateD2, two T5s are duplicates below it: 99 % of the T5 pairs of one particle that share a T3 lie
    below (cut on the squared distance)
The script checks that the current weights of the T5s, evaluated on the rebuilt inputs, give the embeddings in the
ntuples. Those of the pixel seeds are not in the ntuples.
Production model of 2026-12, trained on an NVIDIA L40 (another GPU model gives other weights of the same quality):
  python3 train_embedding_DNN.py "samples_emb/*/chunk_*.root" --seed 42 --out models/embedding.pt --install"""
import argparse
import glob
import os
import re
from concurrent.futures import ProcessPoolExecutor

import awkward as ak
import numpy as np
import torch
import uproot

CORE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")
LAYERS = ("fc1", "fc2", "fc3")
DR2, MAX_PAIRS = 0.02, 1000
SEEDS_KEPT, T5S_FOUND = 0.95, 0.99  # shares that define the two cuts
SCORES = [f"t5_t3_{n}Score{i}" for i in (1, 2) for n in ("fake", "prompt", "displaced")]
T5 = ["t5_innerRadius", "t5_bridgeRadius", "t5_outerRadius", "t5_t3_idx0", "t5_t3_idx1", "t5_sim_vxy", "t5_eta",
      "t5_phi", "t5_simIdxAll", "t5_embed"] + SCORES
T5 += [f"t5_t3_{h}_{p}" for h in (0, 2, 4) for p in ("eta", "phi", "z", "r")]
PLS = ["pLS_" + n for n in ("isFake", "isQuad", "eta", "phi", "etaErr", "pt", "ptErr", "circleCenterX",
                           "circleCenterY", "circleRadius", "simIdxAll")]


def constants(space, *names):
    """constants of a namespace of Common.h"""
    text = open(CORE + "/interface/alpaka/Common.h").read()
    text = re.search(rf"namespace {space} {{(.*?)}}  // namespace {space}", text, re.S)[1]
    return [float(re.search(rf"float {name} = ([\d.]+)f;", text)[1]) for name in names]


Z_MAX, R_MAX, ETA_MAX = constants("t5dnn", "kZ_max", "kR_max", "kEta_norm")
SEED_ETA, SEED_ETA_ERR = constants("plsembdnn", "kEta_norm", "kEtaErr_norm")


def dphi(a, b):
    return np.angle(np.exp(1j * (a - b)))


def t5_inputs(g):
    inner, outer = g("t5_t3_idx0").astype(int), g("t5_t3_idx1").astype(int)
    slots = ((0, inner), (2, inner), (4, inner), (2, outer), (4, outer))
    eta, phi, z, r = [[g(f"t5_t3_{h}_{p}")[t3] for h, t3 in slots] for p in ("eta", "phi", "z", "r")]
    aeta, z = [np.abs(v) for v in eta], [np.abs(v) for v in z]
    x = [eta[0] / ETA_MAX, np.cos(phi[0]), np.sin(phi[0]), z[0] / Z_MAX, r[0] / R_MAX]
    for k in range(1, 5):
        x += [aeta[k] - aeta[k - 1], dphi(phi[k], phi[k - 1]), (z[k] - z[k - 1]) / Z_MAX, (r[k] - r[k - 1]) / R_MAX]
    x += [1 / g("t5_innerRadius"), 1 / g("t5_bridgeRadius"), 1 / g("t5_outerRadius")]
    s = [g(n) for n in SCORES]
    return np.stack(x + s[:3] + [b - a for a, b in zip(s[:3], s[3:])], 1).astype(np.float32), phi[0]


def pls_inputs(g):
    x = [g("pLS_eta") / SEED_ETA, g("pLS_etaErr") / SEED_ETA_ERR, np.cos(g("pLS_phi")), np.sin(g("pLS_phi")),
         1 / g("pLS_pt"), np.log10(g("pLS_ptErr")), g("pLS_isQuad"), np.log10(np.abs(g("pLS_circleCenterX"))),
         np.log10(np.abs(g("pLS_circleCenterY"))), np.log10(g("pLS_circleRadius"))]
    return np.stack(x, 1).astype(np.float32)


def near(eta1, phi1, eta2, phi2):
    """index pairs with dR^2 < DR2"""
    order = np.argsort(eta2)
    first, last = (np.searchsorted(eta2[order], eta1 + d) for d in (-(DR2**0.5), DR2**0.5))
    i = np.repeat(np.arange(len(eta1)), last - first)
    j = order[np.arange(len(i)) - np.repeat(np.cumsum(last - first) - last, last - first)]
    close = (eta1[i] - eta2[j]) ** 2 + dphi(phi1[i], phi2[j]) ** 2 < DR2
    return i[close], j[close]


def load_file(arg):
    """T5-T5, seed-T5: columns event, inputs of both objects, 0 = same / 1 = different particle, displaced; T5s of the
    same particle with a shared T3: event, inputs of both; number of events"""
    number, name = arg
    rng = np.random.default_rng(number)
    pairs, shared = ([], []), []
    leading = lambda v: ak.to_numpy(ak.fill_none(ak.firsts(v, axis=1), -1))
    events, model = uproot.open(name)["tree"].arrays(T5 + PLS), installed("T5", 30)
    for n, ev in enumerate(events):
        g = lambda b: ak.to_numpy(ev[b]).astype(np.float64)
        if len(ev["t5_eta"]) < 2:
            continue

        def add(kind, i, j, xi, xj, sim_i, sim_j, displaced):
            same = sim_i[i] == sim_j[j]
            for label, chosen in ((0, same & (sim_i[i] >= 0)), (1, ~same)):
                k = rng.permutation(np.where(chosen)[0])[:MAX_PAIRS]
                pairs[kind].append((np.full(len(k), n), xi[i[k]], xj[j[k]], np.full(len(k), label),
                                    displaced(i[k], j[k])))

        x, phi0 = t5_inputs(g)
        sim, moved, ok = leading(ev["t5_simIdxAll"]), g("t5_sim_vxy") > 0.1, np.isfinite(x).all(1)
        rebuilt = np.array(model(torch.tensor(x[ok])).tolist())
        assert np.abs(rebuilt - g("t5_embed")[ok]).max() < 0.01, f"{name}: not the embeddings of the current weights"
        i, j = near(x[:, 0] * ETA_MAX, phi0, x[:, 0] * ETA_MAX, phi0)
        use = (i < j) & ok[i] & ok[j]
        i, j = i[use], j[use]
        add(0, i, j, x, x, sim, sim, lambda a, b: moved[a] | moved[b])
        t3 = np.stack([g("t5_t3_idx0"), g("t5_t3_idx1")], 1)
        k = np.where((sim[i] == sim[j]) & (sim[i] >= 0) & (t3[i] == t3[j]).any(1))[0]
        k = rng.permutation(k)[:MAX_PAIRS]
        shared.append((np.full(len(k), n), x[i[k]], x[j[k]]))
        xs = pls_inputs(g)
        seeds = np.where((g("pLS_isFake") == 0) & (g("pLS_isQuad") == 1) & np.isfinite(xs).all(1))[0]
        i, j = near(g("pLS_eta")[seeds], g("pLS_phi")[seeds], g("t5_eta"), g("t5_phi"))
        i, j = seeds[i[ok[j]]], j[ok[j]]
        add(1, i, j, xs, x, leading(ev["pLS_simIdxAll"]), sim, lambda a, b: moved[b])
    return [[np.concatenate(c) for c in zip(*p)] for p in (*pairs, shared)], len(events)


def load(files):
    """the three kinds of pairs of all files, the events numbered in the order of the files"""
    with ProcessPoolExecutor(8) as pool:
        parts, sizes = zip(*pool.map(load_file, enumerate(files)))
    first = np.cumsum((0,) + sizes)
    for part, n in zip(parts, first):
        for columns in part:
            columns[0] += n
    return [[np.concatenate(c) for c in zip(*p)] for p in zip(*parts)], first[-1]


def auc(distance, different):
    rank = np.empty(len(distance))
    rank[np.argsort(distance)] = np.arange(1, len(distance) + 1)
    n = different.sum()
    return (rank[different].sum() - n * (n + 1) / 2) / n / (len(distance) - n)


def network(n_in):
    n = torch.nn
    return n.Sequential(n.Linear(n_in, 32), n.ReLU(), n.Linear(32, 32), n.ReLU(), n.Linear(32, 6))


def header(name):
    return f"{CORE}/src/alpaka/{name}EmbedNetworkWeights.h"


def installed(name, n_in):
    """the network of a weights header in src/alpaka"""
    model, text = network(n_in), open(header(name)).read()
    for layer, fc in zip(model[::2], LAYERS):
        for p, array in ((layer.bias, "bias_"), (layer.weight, "wgtT_")):
            body = re.search(rf"{array}{fc}\[.*?= \{{(.*?)\}};", text, re.S)[1]
            v = torch.tensor([float(w) for w in re.findall(r"-?\d+\.\d+(?:e-?\d+)?", body)])
            p.data = v if array == "bias_" else v.reshape(p.shape[1], p.shape[0]).T.clone()
    return model


def replace(path, *changes):
    text = open(path).read()
    for old, new in changes:
        text, n = re.subn(rf"({old} = )[^;]*;", lambda m: m[1] + new + ";", text)
        assert n == 1, old
    open(path, "w").write(text)


def array(values):
    return "{" + ", ".join(array(v) if isinstance(v, list) else f"{v:.7f}f" for v in values) + "}"


def install(t5, pls, seed_cuts, d2_cut):
    """write the weights and the cuts into the code"""
    for name, model in (("T5", t5), ("pLS", pls)):
        layers = [(fc, layer.bias.tolist(), layer.weight.T.tolist()) for fc, layer in zip(LAYERS, model[::2])]
        replace(header(name), *[(rf"bias_{fc}\[\d+\]", array(b)) for fc, b, _ in layers],
                *[(rf"wgtT_{fc}\[\d+\]\[\d+\]", array(w)) for fc, _, w in layers])
    cuts = ", ".join(f"{v:.4f}f" for v in seed_cuts)
    replace(CORE + "/interface/alpaka/Common.h", (r"kWP\[kEtaBins\]", "{" + cuts + "}"),
            ("kMaxDuplicateD2", f"{d2_cut:.2g}f"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--out", required=True)
    ap.add_argument("--install", action="store_true", help="write weights and cuts, then run clang-format")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    (t5t5, plst5, shared), n_events = load(sorted(glob.glob(a.files), key=os.path.basename))
    held = np.random.default_rng(1).permutation(n_events)[: n_events // 5]

    old = installed("T5", 30).to(device), installed("pLS", 10).to(device)
    t5, pls = network(30).to(device), network(10).to(device)
    optimizer = torch.optim.Adam([*t5.parameters(), *pls.parameters()], lr=0.0025)
    data = []
    for event, xi, xj, label, displaced in (t5t5, plst5):
        use = ~np.isin(event, held)
        columns = (xi, xj, label, np.where(displaced, 5, 1))
        data.append([torch.tensor(np.ascontiguousarray(v[use], np.float32)).to(device) for v in columns])
    n = min(len(d[0]) for d in data)

    def loss(left, right, xi, xj, label, weight):
        d = (((left(xi) - right(xj)) ** 2).sum(1) + 1e-6).sqrt()
        return (((1 - label) * d**2 + label * (1 - d).clamp(min=0) ** 2) * weight).mean()

    for _ in range(a.epochs):
        order = [torch.randperm(len(d[0]), device=device) for d in data]
        for i in range(0, n, 1024):
            batch = [[c[o[i : i + 1024]] for c in d] for d, o in zip(data, order)]
            total = loss(t5, t5, *batch[0]) + loss(pls, t5, *batch[1])
            optimizer.zero_grad()
            total.backward()
            optimizer.step()

    def distance(left, right, columns):
        use = np.isin(columns[0], held)
        with torch.no_grad():
            parts = [(left(torch.tensor(p).to(device)) - right(torch.tensor(q).to(device))).square().sum(1).sqrt().cpu()
                     for p, q in zip(*[np.array_split(c[use], use.sum() // 100000 + 1) for c in columns[1:3]])]
        return np.array(torch.cat(parts).tolist()), [c[use] for c in columns]

    for name, (left, right) in (("installed", old), ("new", (t5, pls))):
        d5, c5 = distance(left, left, t5t5)
        dp, cp = distance(right, left, plst5)
        print(f"AUC of the held-out events, {name}: T5-T5 {auc(d5, c5[3] == 1):.4f}, seed-T5 {auc(dp, cp[3] == 1):.4f}")
        same, b = cp[3] == 0, np.minimum(np.abs(cp[1][:, 0]) * 4 // 0.25, 9).astype(int)
        seed_cuts = np.array([np.quantile(dp[~same & (b == k)], 1 - SEEDS_KEPT) for k in range(10)])
        print(f"  the cuts on the seeds find {(dp < seed_cuts[b])[same].mean():.4f} of the duplicates")
    d2_cut = np.quantile(distance(t5, t5, shared)[0] ** 2, T5S_FOUND)
    torch.save({"t5": t5.state_dict(), "pls": pls.state_dict()}, a.out)
    if a.install:
        install(t5, pls, seed_cuts, d2_cut)


if __name__ == "__main__":
    main()
