#!/usr/bin/env python3
"""Trains the network of TrackTorchClassifierAlpaka and writes it as TorchScript.

    ./train.py --background ttbar_*.root qcd_*.root --signal muons_*.root --output model.pt

The files are written by TrackTorchClassifierNtuplizer. In the background files every charged particle of the crossing
has its truth, so all their tracks are used. In the signal files the truth of the pileup is not complete, so only the
true tracks of the signal are used. With --fold K the events with event number % 5 == K are left out, to test on them.
"""

import argparse

import awkward as ak
import numpy as np
import torch
import uproot
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn, update_bn

# columns of TrackTorchClassifierFeaturesSoA and the scale of each inside the logarithm of the model
FEATURES = {
    "dxyBeamSpot": 100, "dzBeamSpot": 10, "dxyError": 1000, "dzError": 100, "normalizedChi2": 1, "eta": 1, "phi": 1,
    "etaError": 1000, "phiError": 1000, "ndof": 1, "lostInnerHits": 1, "lostOuterHits": 1, "layersWithoutMeas": 1,
    "validPixelHits": 1, "validStripHits": 1,
}
MIN_PT = 0.8  # GeV, pT cut of hltGeneralTracks
TRUE_FRACTION = 0.75  # a true track has more than this fraction of its hits from one particle, as in the validation
DISPLACED_VXY = (2.5, 60)  # cm, radius at which a displaced particle starts
DISPLACED_MIN_PT = 0.9  # GeV
HIGH_PT = 10  # GeV
RARE_WEIGHT = 10  # of fakes, displaced and high-pT tracks, the other true tracks have 1
FOLDS = 5


class ResidualBlock(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(size, size), nn.BatchNorm1d(size), nn.ELU(), nn.Linear(size, size), nn.BatchNorm1d(size)
        )
        self.activation = nn.ELU()

    def forward(self, x):
        return self.activation(x + self.block(x))


class TrackPurityDNN(nn.Module):
    """Takes the features as the extractor fills them, returns the logit of a true track"""

    def __init__(self, sizes=(256, 128, 64, 32), n_blocks=3):
        super().__init__()
        self.register_buffer("scale", torch.tensor([float(s) for s in FEATURES.values()]))
        self.register_buffer("mean", torch.zeros(len(FEATURES)))
        self.register_buffer("width", torch.ones(len(FEATURES)))
        layers, last = [], len(FEATURES)
        for size in sizes:
            layers += [nn.Linear(last, size), nn.BatchNorm1d(size), nn.ELU()]
            last = size
        layers.append(nn.Linear(last, last))
        layers += [ResidualBlock(last) for _ in range(n_blocks)]
        layers.append(nn.Linear(last, 1))
        self.layers = nn.Sequential(*layers)

    def transform(self, features):
        # the detector is symmetric in phi, z and charge: only |dxy|, |eta| and dz along the track direction count
        dxy, dz, errors_chi2, eta, phi, others = features.split([1, 1, 3, 1, 1, features.shape[1] - 7], 1)
        x = torch.cat([dxy.abs(), dz * eta.sign(), errors_chi2, eta.abs(), torch.zeros_like(phi), others], 1)
        return x.sign() * torch.log1p(x.abs() * self.scale)

    def forward(self, features):
        return self.layers((self.transform(features) - self.mean) / self.width)


class Classifier(nn.Module):
    """The exported model: probability of a true track"""

    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, features):
        return torch.sigmoid(self.network(features))


def load(files, signal_only, fold):
    """Features, truth and weight of the tracks"""
    features, truth, weights = [], [], []
    for name in files:
        a = uproot.open(name)["trackTorchClassifierNtuplizer/tracks"].arrays()
        n_tracks = ak.to_numpy(ak.num(a["pt"]))
        column = {k: ak.to_numpy(ak.flatten(a[k])) for k in a.fields if k not in ("event", "features")}
        x = ak.to_numpy(ak.flatten(a["features"])).reshape(-1, len(FEATURES))
        true = column["nMatchedHits"] > TRUE_FRACTION * column["nHits"]
        vxy, particle_pt = column["particleVxy"], column["particlePt"]
        displaced = (vxy > DISPLACED_VXY[0]) & (vxy < DISPLACED_VXY[1]) & (particle_pt > DISPLACED_MIN_PT)
        common = true & ~displaced & (particle_pt < HIGH_PT)
        weight = np.where(common, 1, RARE_WEIGHT)
        keep = column["pt"] > MIN_PT
        if fold is not None:
            keep &= np.repeat(ak.to_numpy(a["event"]) % FOLDS, n_tracks) != fold
        if signal_only:
            keep &= true & (column["particleIsSignal"] == 1)
        for values, value in ((features, x), (truth, true), (weights, weight)):
            values.append(value[keep])
    return (np.concatenate(v).astype(np.float32) for v in (features, truth, weights))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--background", nargs="+", required=True, help="files with the truth of all particles")
    parser.add_argument("--signal", nargs="*", default=[], help="files with the truth of the signal only")
    parser.add_argument("--output", required=True)
    parser.add_argument("--fold", type=int, choices=range(FOLDS), help="part of the events that is left out")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.manual_seed(args.seed)

    inputs = ((args.background, False), (args.signal, True))
    samples = [load(files, signal_only, args.fold) for files, signal_only in inputs if files]
    # PyTorch of CMSSW has no numpy support, but reads any buffer
    x, y, w = (torch.frombuffer(np.concatenate(v), dtype=torch.float32).to(args.device) for v in zip(*samples))
    x = x.reshape(-1, len(FEATURES))
    print(f"{len(y)} tracks, {int(y.sum())} of them true")

    network = TrackPurityDNN().to(args.device)
    transformed = network.transform(x)
    network.mean.copy_(transformed.mean(0))
    network.width.copy_(transformed.std(0) + 1e-6)

    # tracks are drawn in proportion to their weight, so that every batch has many fakes and displaced tracks
    cumulative = torch.cumsum(w.double(), 0)

    def batches(n):
        for _ in range(n):
            draw = torch.rand(args.batch_size, device=args.device, dtype=torch.float64) * cumulative[-1]
            i = torch.searchsorted(cumulative, draw).clamp_(max=len(y) - 1)
            yield x[i], y[i]

    average = AveragedModel(network, multi_avg_fn=get_ema_multi_avg_fn(0.998))
    optimizer = torch.optim.AdamW(network.parameters(), weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, total_steps=args.steps, pct_start=0.2)
    total = 0.0
    for step, (features, truth) in enumerate(batches(args.steps), 1):
        loss = nn.functional.binary_cross_entropy_with_logits(network(features)[:, 0], truth)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        average.update_parameters(network)
        total += loss.item()
        if step % 500 == 0:
            print(f"step {step}, loss {total / 500:.4f}", flush=True)
            total = 0.0
    update_bn(batches(300), average)

    torch.jit.script(Classifier(average.module).eval().cpu()).save(args.output)


if __name__ == "__main__":
    main()
