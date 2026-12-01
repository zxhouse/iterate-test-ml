"""Build an exhaustively enumerated neural-network design landscape.

Every one of the 2^10 = 1024 configurations of a multilayer perceptron is
trained with S independent seeds on a real dataset. For every (configuration,
seed) pair we store the accuracy on a validation split and on a held-out test
split. The resulting table is a tabular benchmark in the sense of
NAS-Bench-101/201: a "test" of a configuration in the simulations is a draw of
one stored training run, and the utility of a configuration is the mean over
its stored runs, so both the optimum and every local optimum are known exactly.

Seeds are trained simultaneously as a batch of independent networks (batched
matrix products), each with its own initialisation, data order and dropout masks.

Usage: python scripts/build_mlp_bench.py --dataset fashion --seeds 8 --out benchmarks/mlp_fashion.npz
"""
import argparse
import itertools
import math
import time

import numpy as np
import torch
import torch.nn.functional as Fn

FEATURES = [
    ("wide", "hidden width 128 instead of 32"),
    ("deep", "two hidden layers instead of one"),
    ("tanh", "tanh activation instead of ReLU"),
    ("adam", "Adam instead of SGD with momentum 0.9"),
    ("high_lr", "learning rate x10 (SGD 0.01->0.1, Adam 1e-3->1e-2)"),
    ("wdecay", "L2 weight decay 5e-4"),
    ("dropout", "dropout 0.3 on hidden layers"),
    ("big_batch", "batch size 256 instead of 64"),
    ("standardise", "z-score inputs instead of [0,1] scaling"),
    ("cosine", "cosine learning-rate decay instead of constant"),
]


def load(name, rng):
    if name == "digits":
        from sklearn.datasets import load_digits
        d = load_digits()
        X, y = d.data.astype(np.float32), d.target.astype(np.int64)
        n_tr, n_va = 900, 400
        epochs = 20
    elif name == "fashion":
        z = np.load("data/fashion.npz", allow_pickle=True)
        X, y = z["X"], z["y"].astype(np.int64)
        n_tr, n_va = 3000, 2000
        epochs = 8
    elif name == "letter":
        z = np.load("data/letter.npz", allow_pickle=True)
        X = z["X"]
        _, y = np.unique(z["y"], return_inverse=True)
        y = y.astype(np.int64)
        n_tr, n_va = 4000, 2000
        epochs = 10
    else:
        raise ValueError(name)
    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]
    n_te = min(len(X) - n_tr - n_va, 8000)
    parts = (slice(0, n_tr), slice(n_tr, n_tr + n_va), slice(n_tr + n_va, n_tr + n_va + n_te))
    Xtr, Xva, Xte = (X[s] for s in parts)
    ytr, yva, yte = (y[s] for s in parts)
    return Xtr, ytr, Xva, yva, Xte, yte, epochs


def prep_inputs(Xtr, Xva, Xte, standardise):
    if standardise:
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        f = lambda A: (A - mu) / sd
    else:
        lo, hi = Xtr.min(0), Xtr.max(0)
        f = lambda A: (A - lo) / (hi - lo + 1e-6)
    return [torch.tensor(f(A), dtype=torch.float32) for A in (Xtr, Xva, Xte)]


def train_config(cfg, data, S, seed0, epochs):
    Xtr_raw, ytr, Xva_raw, yva, Xte_raw, yte = data
    wide, deep, tanh, adam, high_lr, wd, drop, big, stdz, cosine = cfg
    Xtr, Xva, Xte = prep_inputs(Xtr_raw, Xva_raw, Xte_raw, stdz)
    ytr_t = torch.tensor(ytr)
    n, d = Xtr.shape
    C = int(max(ytr.max(), yva.max(), yte.max()) + 1)
    h = 128 if wide else 32
    sizes = [d, h] + ([h] if deep else []) + [C]
    g = torch.Generator().manual_seed(seed0)
    params = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        bound = 1.0 / math.sqrt(a)
        W = (torch.rand(S, a, b, generator=g) * 2 - 1) * bound * math.sqrt(3)  # LeCun-uniform initialisation (variance 1/fan_in)
        bb = torch.zeros(S, 1, b)
        params += [W.requires_grad_(), bb.requires_grad_()]
    act = torch.tanh if tanh else torch.relu
    p_drop = 0.3 if drop else 0.0
    if adam:
        lr = 1e-2 if high_lr else 1e-3
        opt = torch.optim.Adam(params, lr=lr, weight_decay=5e-4 if wd else 0.0)
    else:
        lr = 0.1 if high_lr else 0.01
        opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=5e-4 if wd else 0.0)
    bs = 256 if big else 64
    steps_per_epoch = math.ceil(n / bs)
    total = steps_per_epoch * epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, (lambda t: 0.5 * (1 + math.cos(math.pi * t / total))) if cosine else (lambda t: 1.0))

    def forward(Xb, train):
        z = Xb
        L = len(params) // 2
        for i in range(L):
            z = torch.baddbmm(params[2 * i + 1], z, params[2 * i])
            if i < L - 1:
                z = act(z)
                if train and p_drop > 0:
                    z = Fn.dropout(z, p_drop, training=True)
        return z

    for ep in range(epochs):
        perms = torch.stack([torch.randperm(n, generator=g) for _ in range(S)])  # S x n
        for st in range(steps_per_epoch):
            ib = perms[:, st * bs:(st + 1) * bs]
            Xb = Xtr[ib]  # S x B x d
            yb = ytr_t[ib]
            out = forward(Xb, True)
            loss = Fn.cross_entropy(out.reshape(-1, C), yb.reshape(-1), reduction="mean") * S
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    with torch.no_grad():
        def acc(X, y):
            out = forward(X.unsqueeze(0).expand(S, -1, -1), False)
            pred = out.argmax(-1).numpy()
            a = (pred == y[None, :]).mean(1)
            a[~np.isfinite(out.numpy()).all(axis=(1, 2))] = 1.0 / C  # diverged runs score chance
            return a
        return acc(Xva, yva), acc(Xte, yte)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--seed-base", type=int, default=1000,
                    help="base of per-configuration generator seeds; use a different base for extra seeds")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(12345)
    Xtr, ytr, Xva, yva, Xte, yte, epochs = load(args.dataset, rng)
    data = (Xtr, ytr, Xva, yva, Xte, yte)
    configs = list(itertools.product([0, 1], repeat=len(FEATURES)))
    val = np.zeros((len(configs), args.seeds), np.float32)
    test = np.zeros_like(val)
    secs = np.zeros(len(configs), np.float32)
    t0 = time.time()
    for i, cfg in enumerate(configs):
        t = time.time()
        val[i], test[i] = train_config(cfg, data, args.seeds, args.seed_base + i, epochs)
        secs[i] = time.time() - t
        if i % 32 == 0:
            print(f"{args.dataset} {i}/{len(configs)} val={val[i].mean():.4f}+-{val[i].std():.4f} "
                  f"elapsed={time.time()-t0:.0f}s", flush=True)
            np.savez_compressed(args.out + ".partial.npz", val=val[:i + 1], test=test[:i + 1])
    np.savez_compressed(args.out, configs=np.array(configs, np.int8), val=val, test=test, secs=secs,
                        features=np.array([f for f, _ in FEATURES]),
                        feature_desc=np.array([d for _, d in FEATURES]),
                        meta=np.array([args.dataset, str(epochs), str(len(Xtr)), str(len(Xva)), str(len(Xte))]))
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
