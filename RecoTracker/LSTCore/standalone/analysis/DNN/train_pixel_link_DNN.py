#!/usr/bin/env python3
"""Train the pixel link network: one 19-48-48-1 network that decides pT3 and pT5 building. Commands, samples and the
settings of the shipped network: pixel_link_DNN.md.

Subcommands (WORK = a work directory with dump/, rows/, models/):
  extract WORK TAG [TAG ...]  dump/TAG.root (the -d network-off ntuple, pixel_link_DNN.md) -> rows/tags/TAG.npz
  combine WORK                rows/tags/fit_<dom>_*.npz -> rows/fit_<dom>_<use>.npz (use pt3 / pt5)
  train WORK --out MODEL.pt   the training below, on rows/fit_<dom>_<use>.npz

Rows: every pT3 and pT5 of the -d build with the link working-point test switched off, i.e. every (pLS, T3) and (pLS,
T5) pair that passes the cuts in front of the network, with its 19 inputs (branches pT3x_linkInputs / pT5x_linkInputs,
computed by computeLinkTargetInputs) and the sims matched to the pLS and to the target (pT3x_plsSim, pT3x_t3Sim, ...).
Recipe: label = pLS sim == target sim (the best sim of each, matched to more than 0.75 of its hits); HLT rows only where
the pLS matches a stored sim (signal-only truth); displaced true rows x8 (1 <= vxy < 5 cm) and x16 (vxy >= 5 cm);
positive weight per use from the offline training rows; loss shares 1/2 per use and per sample inside a use (off 24/49,
jets 25/98, HLT 25/98); one-sided focal factor sigmoid(z)^2 on fakes; inputs clipped to the [0.1 %, 99.9 %] quantiles of
the offline training rows (flags to [0, 1], nMD to [3, 7]; a non-finite input maps to the lower bound, as on the device)
and standardised on them; n-48-48-1 ReLU, logit out; Adam 3e-3 with cosine decay to 1e-5, batch 16384, 120 epochs; kept
epoch = best minimum over (sample x use) of the AUC on the calibration part (20 % of the FIT events of each sample,
drawn once for its pT3 and pT5 rows, seed 42). Deterministic on the CPU for a fixed seed and thread count."""

import argparse
import os
import time
import zlib

import numpy as np
import torch

KR1GEV = 1.0 / (2.99792458e-3 * 3.8)  # kR1GeVf = 1 / (kC kB), kB and kC of RecoTracker/LSTGeometry/interface/Common.h
DOMS = ["hlt", "off", "jet"]
USES = ["pt3", "pt5"]
NAMES = [
    "log_rpix",
    "log_rpixErr",
    "absEta",
    "etaErr",
    "isQuad",
    "dBeta0",
    "dBeta1",
    "logRphi0",
    "logDz0",
    "logMaxRphi",
    "logMaxDz",
    "dKappa",
    "log1pCDist",
    "residInTgt",
    "log_rTgt",
    "dTanL",
    "chargeAgree",
    "nMD",
    "logRt0",
]
FLAGS = ("isQuad", "chargeAgree")
SHARE = {"off": 24 / 49, "jet": 25 / 98, "hlt": 25 / 98}  # per sample inside each use

# branches of the -d ntuple per use: (prefix, target) -> <prefix>linkInputs, <prefix><target>Sim, ...
BRANCHES = {"pt3": ("pT3x_", "t3"), "pt5": ("pT5x_", "t5")}
COLS = ["use"] + [f"u{i}" for i in range(len(NAMES))]
COLS += ["logit_cpp", "pls_sim", "tgt_sim", "label", "sim_vxy", "entry"]
COL = {c: i for i, c in enumerate(COLS)}


def extract(work, tag):
    import awkward as ak
    import uproot

    tree = uproot.open(f"{work}/dump/{tag}.root")["tree"]
    # the writer fills events in the order they finish (several streams): order them by a CRC of their sim pT list
    key = np.array([zlib.crc32(np.asarray(v, np.float32).tobytes()) for v in tree["sim_pt"].array(library="np")])
    assert len(np.unique(key)) == len(key), tag
    rank = np.empty(len(key), np.int64)
    rank[np.argsort(key, kind="stable")] = np.arange(len(key))
    parts = []
    for iu, use in enumerate(USES):
        pre, tgt = BRANCHES[use]
        names = [pre + "linkInputs", pre + "linkLogit", pre + "plsSim", pre + tgt + "Sim", pre + "plsSimVxy"]
        a = tree.arrays(names, library="ak")
        n = ak.num(a[names[2]]).to_numpy()
        pls, tsim = ak.flatten(a[names[2]]).to_numpy(), ak.flatten(a[names[3]]).to_numpy()
        X = np.zeros((int(n.sum()), len(COLS)), np.float32)
        X[:, COL["use"]] = iu
        X[:, COL["u0"] : COL["u0"] + len(NAMES)] = ak.to_numpy(ak.flatten(a[pre + "linkInputs"], axis=1))
        X[:, COL["logit_cpp"]] = ak.flatten(a[pre + "linkLogit"]).to_numpy()
        X[:, COL["pls_sim"]], X[:, COL["tgt_sim"]] = pls, tsim
        X[:, COL["label"]] = (pls >= 0) & (pls == tsim)
        X[:, COL["sim_vxy"]] = ak.flatten(a[names[4]]).to_numpy()
        X[:, COL["entry"]] = np.repeat(rank, n)
        parts.append(X[np.argsort(X[:, COL["entry"]], kind="stable")])
        most, ntrue = (n.max() if len(n) else 0), int(X[:, COL["label"]].sum())
        print(f"{tag} {use}: events {len(n)} rows {len(X)} (most in one event {most}) true {ntrue}")
    os.makedirs(f"{work}/rows/tags", exist_ok=True)
    np.savez(f"{work}/rows/tags/{tag}.npz", X=np.concatenate(parts), cols=np.array(COLS))


def combine(work):
    tags = sorted(f[:-4] for f in os.listdir(f"{work}/rows/tags") if f.endswith(".npz"))
    groups = {}
    for tg in tags:
        split, dom = tg.split("_")[:2]
        if split == "fit":  # only the FIT rows are trained on
            groups.setdefault((split, dom), []).append(tg)
    for (split, dom), tl in groups.items():
        parts = {use: [] for use in USES}
        for ti, tg in enumerate(tl):
            z = np.load(f"{work}/rows/tags/{tg}.npz")
            X, cols = z["X"], list(z["cols"])
            tagcol = np.full((len(X), 1), ti, np.float32)
            for iu, use in enumerate(USES):
                m = X[:, cols.index("use")] == iu
                parts[use].append(np.hstack([X[m], tagcol[m]]))
        for use, p in parts.items():
            np.savez(
                f"{work}/rows/{split}_{dom}_{use}.npz",
                X=np.concatenate(p),
                cols=np.array(cols + ["tag"]),
                tags=np.array(tl),
            )
            print(f"rows/{split}_{dom}_{use}.npz: {sum(len(a) for a in p)} rows from {len(tl)} dumps")


def load_rows(work, split, dom, use):
    z = np.load(f"{work}/rows/{split}_{dom}_{use}.npz")
    X, cols = z["X"], list(z["cols"])
    d = {c: X[:, i] for i, c in enumerate(cols)}
    d["n"] = len(X)
    return d


def inputs(d):
    return np.stack([d[f"u{i}"].astype(np.float64) for i in range(len(NAMES))], 1)


def event_key(d, dom):
    return DOMS.index(dom) * 10**9 + d["tag"].astype(np.int64) * 10**6 + d["entry"].astype(np.int64)


def calib_masks(keys, seed=42, frac=0.2):
    """the calibration part of one sample: 20 % of its FIT events, drawn once from the events of all its row sets (by
    event key, seeded) and held out of the gradient; keys = {use: event keys of the rows}, returns {use: row mask}"""
    u = np.unique(np.concatenate(list(keys.values())))
    rng = np.random.default_rng(seed)
    cal = set(rng.permutation(u)[: int(round(frac * len(u)))].tolist())
    return {use: np.array([k in cal for k in kk.tolist()]) for use, kk in keys.items()}


def auc(score, y):
    """ROC AUC, ties averaged"""
    y = y > 0.5
    if y.sum() == 0 or (~y).sum() == 0:
        return float("nan")
    o = np.argsort(score, kind="mergesort")
    s, yy = score[o], y[o]
    _, start = np.unique(s, return_index=True)
    npos = np.add.reduceat(yy.astype(np.float64), start)
    nneg = np.add.reduceat((~yy).astype(np.float64), start)
    cn = np.cumsum(nneg) - nneg
    return float((npos * (cn + 0.5 * nneg)).sum() / (npos.sum() * nneg.sum()))


def clip_apply(X, lo, hi):
    # a non-finite input (NaN or an infinity of either sign) maps to lo, as on the device (NeuralNetwork.h)
    X = np.where(np.isfinite(X) & (X >= lo), X, lo)
    return np.where(X <= hi, X, hi)


def to_t(a, dtype=np.float32):
    """numpy -> torch through the buffer protocol (works without the torch NumPy bridge)"""
    a = np.ascontiguousarray(a, dtype=dtype)
    tdt = {np.dtype(np.float32): torch.float32, np.dtype(np.float64): torch.float64, np.dtype(np.int64): torch.int64}[
        a.dtype
    ]
    if a.size == 0:
        return torch.zeros(a.shape, dtype=tdt)
    return torch.frombuffer(bytearray(a.tobytes()), dtype=tdt).reshape(a.shape)


def to_np(t):
    t = t.detach().contiguous()
    out = np.empty(tuple(t.shape), dtype={torch.float32: np.float32, torch.float64: np.float64}[t.dtype])
    if out.size:
        torch.frombuffer(out, dtype=t.dtype).reshape(t.shape).copy_(t)
    return out


def network(n_in, hidden):
    return torch.nn.Sequential(
        torch.nn.Linear(n_in, hidden),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden, hidden),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden, 1),
    )


def model_logits(model_path, d):
    """logits of a trained model (train --out) on a row dict, as the training evaluates them"""
    m = torch.load(model_path, map_location="cpu", weights_only=False)
    me = m["meta"]
    xs = (clip_apply(inputs(d), np.array(me["lo"]), np.array(me["hi"])) - np.array(me["mu"])) / np.array(me["sd"])
    net = network(len(me["names"]), me["hidden"])
    net.load_state_dict(m["state"])
    with torch.no_grad():
        return to_np(net(to_t(xs.astype(np.float32)))[:, 0]).astype(np.float64)


def vxy_weight(s):
    return np.where(
        s["y"] > 0.5, np.where((s["vxy"] >= 1) & (s["vxy"] < 5), 8.0, np.where(s["vxy"] >= 5, 16.0, 1.0)), 1.0
    )


def train(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    torch.use_deterministic_algorithms(True)
    log = lambda m: print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
    ushare = {use: 1.0 / len(USES) for use in USES}
    S = {}
    for dom in DOMS:
        rows = {}
        for use in USES:
            if not os.path.exists(f"{a.work}/rows/fit_{dom}_{use}.npz"):
                continue
            d = load_rows(a.work, "fit", dom, use)
            keep = d["pls_sim"] >= 0 if dom == "hlt" else np.ones(d["n"], bool)
            if keep.sum() == 0:
                continue
            rows[use] = {k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in d.items()}
        if not rows:
            continue
        cal = calib_masks({use: event_key(d, dom) for use, d in rows.items()}, a.split_seed)
        for use, d in rows.items():
            S[(dom, use)] = dict(
                X=inputs(d), y=d["label"].astype(np.float64), vxy=d["sim_vxy"].astype(np.float64), cal=cal[use]
            )
            s = S[(dom, use)]
            log(
                f"{dom}/{use}: rows {len(s['y'])} true {int(s['y'].sum())} "
                f"(fakes {int((s['y'] < .5).sum())}) calib rows {int(s['cal'].sum())}"
            )
        del rows
    # clip and standardisation on the offline training rows of all uses
    R = np.concatenate([S[k]["X"][~S[k]["cal"]] for k in S if k[0] == "off"])
    lo = np.array(
        [np.nanquantile(np.where(np.isfinite(R[:, j]), R[:, j], np.nan), a.clip_q) for j in range(len(NAMES))]
    )
    hi = np.array(
        [np.nanquantile(np.where(np.isfinite(R[:, j]), R[:, j], np.nan), 1 - a.clip_q) for j in range(len(NAMES))]
    )
    for j, n in enumerate(NAMES):
        if n in FLAGS:
            lo[j], hi[j] = 0.0, 1.0
        if n == "nMD":
            lo[j], hi[j] = 3.0, 7.0
    for s in S.values():
        s["X"] = clip_apply(s["X"], lo, hi)
    R = clip_apply(R, lo, hi)
    mu, sd = R.mean(0), R.std(0)
    sd[sd < 1e-12] = 1.0
    del R
    pw = {}
    for use in USES:
        if ("off", use) not in S:
            pw[use] = 1.0
            continue
        s = S[("off", use)]
        w = vxy_weight(s)
        tr = ~s["cal"]
        pw[use] = float((w[tr] * (1 - s["y"][tr])).sum() / max((w[tr] * s["y"][tr]).sum(), 1e-12))
    Xs, ys, ws, ps = [], [], [], []
    shares = {}
    for (dom, use), s in S.items():
        w = vxy_weight(s)
        share = ushare[use] * SHARE[dom]
        tr = ~s["cal"]
        eff = (w * np.where(s["y"] > 0.5, pw[use], 1.0))[tr].sum()
        if share <= 0 or eff <= 0:
            continue
        w = w * share / eff
        shares[f"{dom}/{use}"] = round(share, 4)
        Xs.append(((s["X"][tr] - mu) / sd).astype(np.float32))
        ys.append(s["y"][tr].astype(np.float32))
        ws.append(w[tr].astype(np.float32))
        ps.append(np.full(int(tr.sum()), pw[use], np.float32))
    Xtr, ytr, wtr, ptr = (to_t(np.concatenate(v)) for v in (Xs, ys, ws, ps))
    del Xs, ys, ws, ps
    log(f"{len(NAMES)} inputs; pos_weight {pw}; shares {shares}; train rows {len(ytr)}")
    CAL = {k: dict(X=to_t(((s["X"][s["cal"]] - mu) / sd).astype(np.float32)), y=s["y"][s["cal"]]) for k, s in S.items()}

    model = network(len(NAMES), a.hidden)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=a.lr_min)
    gen = torch.Generator().manual_seed(a.seed)
    best, best_ep, best_state, hist = -1.0, -1, None, []
    n = len(ytr)
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        tl = tw = 0.0
        for i in range(0, n, a.batch):
            idx = perm[i : i + a.batch]
            z = model(Xtr[idx])[:, 0]
            yb, wb, pb = ytr[idx], wtr[idx], ptr[idx]
            base = pb * yb * torch.nn.functional.softplus(-z) + (1 - yb) * torch.nn.functional.softplus(z)
            fw = torch.where(yb > 0.5, torch.ones_like(z), torch.sigmoid(z.detach()).pow(a.gamma_neg))
            loss = (base * wb * fw).sum() / (wb * fw).sum().clamp_min(1e-12)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            bw = float(wb.sum())
            tl += float(loss.detach()) * bw
            tw += bw
        sched.step()
        model.eval()
        with torch.no_grad():
            res = {}
            for k, c in CAL.items():
                if min(int((c["y"] > 0.5).sum()), int((c["y"] < 0.5).sum())) < a.sel_min:
                    continue
                res[f"{k[0]}/{k[1]}"] = auc(to_np(model(c["X"])[:, 0]).astype(np.float64), c["y"])
        sel = min(res.values())
        hist.append(dict(ep=ep, loss=tl / max(tw, 1e-12), sel=sel, **res))
        if sel > best:
            best, best_ep = sel, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if ep % 10 == 0 or ep == a.epochs - 1:
            log(
                f"ep {ep:3d} loss {tl / max(tw, 1e-12):.5f} sel {sel:.5f} best {best:.5f}@{best_ep} | "
                + " ".join(f"{k} {v:.4f}" for k, v in res.items())
            )
    meta = dict(
        names=NAMES,
        hidden=a.hidden,
        lo=lo.tolist(),
        hi=hi.tolist(),
        mu=mu.tolist(),
        sd=sd.tolist(),
        pos_weight=pw,
        shares=shares,
        best_epoch=best_ep,
        selector=best,
        args=vars(a),
        history=hist,
        torch=torch.__version__,
    )
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(dict(state=best_state, meta=meta), a.out)
    log(f"saved {a.out} (epoch {best_ep}, selector {best:.5f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("work")
    e.add_argument("tags", nargs="+")
    c = sub.add_parser("combine")
    c.add_argument("work")
    t = sub.add_parser("train")
    t.add_argument("work")
    t.add_argument("--out", required=True, help="model file (.pt)")
    t.add_argument("--epochs", type=int, default=120)
    t.add_argument("--seed", type=int, default=42, help="initialisation and shuffling")
    t.add_argument("--split-seed", type=int, default=42, help="calibration split (20 %% of the FIT events)")
    t.add_argument("--threads", type=int, default=8)
    t.add_argument("--batch", type=int, default=16384)
    t.add_argument("--lr", type=float, default=3e-3)
    t.add_argument("--lr-min", type=float, default=1e-5)
    t.add_argument("--hidden", type=int, default=48)
    t.add_argument("--clip-q", type=float, default=0.001)
    t.add_argument("--gamma-neg", type=float, default=2.0)
    t.add_argument("--sel-min", type=int, default=30, help="min rows per class for a (sample, use) selector cell")
    a = ap.parse_args()
    if a.cmd == "extract":
        for tg in a.tags:
            extract(a.work, tg)
    elif a.cmd == "combine":
        combine(a.work)
    else:
        train(a)


if __name__ == "__main__":
    main()
