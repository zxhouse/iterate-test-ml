"""Ex-ante estimation of the noise-to-gap ratio rho from a small pilot, and the identification floor
as a function of the number of search runs per configuration.

Pilot (what a practitioner can do before committing a budget):
  1. train P random configurations once;
  2. re-train the k = P/20 best of them (top 5% of the pilot by their single run) until each has n runs;
  3. sigma_hat = pooled within-configuration s.d. of those k configurations;
     s_hat^2   = variance of their k means minus sigma_hat^2 / n (floored at a small positive value);
     rho_hat   = sigma_hat / s_hat.
Pilot cost: P + k (n - 1) training runs. Tests are fresh search runs of the held-out MLP landscapes
(never the 8 truth runs), with deviations stretched by the noise multiplier m as in the allocation
experiment. The target is the rho used in the paper (m x seed s.d. among the top 5% / s.d. of their
utilities), i.e. the x-axis of Fig. 4b.

Floor vs runs: U_truth(argmax U_truth) - U_truth(argmax mean of n search runs) over 2,000 random
partitions of the 24 runs into 8 truth runs and n of the remaining 16 (n = 2, 4, 8, 12, 16).

python scripts/rho_pilot.py -> results/rho_pilot.csv, results/table_rho_pilot.csv, results/floor_vs_runs.csv
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dtml.landscape import load_mlp_fresh  # noqa: E402

RES = os.path.join(ROOT, "results")
B = os.path.join(ROOT, "benchmarks")
REPS = 500


def true_rho(L, m):
    S = L.summary()
    return m * S["seed_sd_top5"] / S["Usd_top5"]


def pilot(L, P, n, rng):
    L.reset()
    k = max(5, P // 20)
    cand = rng.choice(L.n, P, replace=False)
    y1 = np.array([L.test(int(p), rng) for p in cand])
    top = cand[np.argsort(-y1)[:k]]
    ys = np.array([[y1[np.where(cand == p)[0][0]]] + [L.test(int(p), rng) for _ in range(n - 1)] for p in top])
    sig2 = ys.var(1, ddof=1).mean()
    means = ys.mean(1)
    s2 = max(means.var(ddof=1) - sig2 / n, 1e-10)
    return np.sqrt(sig2) / np.sqrt(s2), P + k * (n - 1)


def main():
    rows = []
    for d in ("digits", "letter", "fashion"):
        L = load_mlp_fresh(d)
        for m in (1.0, 2.0, 4.0):
            L.noise_mult = m
            rho = true_rho(L, m)
            for P in (100, 200):
                for n in (2, 3, 5):
                    rng = np.random.default_rng(hash((d, m, P, n)) % 2**32)
                    for r in range(REPS):
                        rh, cost = pilot(L, P, n, rng)
                        rows.append(dict(landscape=d, m=m, rho=rho, P=P, n=n, rep=r, rho_hat=rh, cost=cost))
        L.noise_mult = 1.0
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(RES, "rho_pilot.csv"), index=False)
    D["lr"] = np.log2(D.rho_hat / D.rho)
    D["side"] = (D.rho_hat > 1) == (D.rho > 1)
    T = []
    for (P, n), g in D.groupby(["P", "n"]):
        cell = g.groupby(["landscape", "m"]).agg(rho=("rho", "first"), med=("rho_hat", "median"))
        sp = cell.rho.rank().corr(cell.med.rank())
        # share of pilots whose rho_hat ranks a cell correctly against every other cell of the same landscape
        T.append(dict(P=P, n=n, cost=int(g.cost.iloc[0]), median_ratio=float(2 ** g.lr.median()),
                      q25_ratio=float(2 ** g.lr.quantile(0.25)), q75_ratio=float(2 ** g.lr.quantile(0.75)),
                      within_2x=float((g.lr.abs() <= 1).mean()), same_side_of_1=float(g.side.mean()),
                      spearman_cells=float(sp)))
    T = pd.DataFrame(T)
    T.round(3).to_csv(os.path.join(RES, "table_rho_pilot.csv"), index=False)
    print(T.round(3).to_string())
    print(D.groupby(["landscape", "m", "P", "n"]).agg(rho=("rho", "first"), med=("rho_hat", "median")).round(2).to_string())

    # floor vs number of search runs
    rng = np.random.default_rng(2026)
    F = []
    for d in ("digits", "letter", "fashion"):
        v = np.concatenate([np.load(f"{B}/mlp_{d}.npz")["val"], np.load(f"{B}/mlp_{d}_extra.npz")["val"]], 1)
        for n in (2, 4, 8, 12, 16):
            f = []
            for _ in range(2000):
                perm = rng.permutation(24)
                tr, se = v[:, perm[:8]].mean(1), v[:, perm[8:8 + n]].mean(1)
                f.append(100 * (tr.max() - tr[se.argmax()]))
            F.append(dict(landscape=d, n=n, floor=float(np.mean(f)), p_zero=float(np.mean(np.array(f) < 1e-9))))
    F = pd.DataFrame(F)
    F.round(4).to_csv(os.path.join(RES, "floor_vs_runs.csv"), index=False)
    print(F.pivot(index="n", columns="landscape", values="floor").assign(mean=lambda x: x.mean(1)).round(3))


if __name__ == "__main__":
    main()
