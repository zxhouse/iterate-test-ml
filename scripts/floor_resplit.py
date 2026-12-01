"""Identification floor over random partitions of the 24 MLP seeds into 16 search and 8 truth seeds.

floor = U_truth(argmax U_truth) - U_truth(argmax U_search): the regret of a search that trained
every configuration on all 16 search seeds and shipped the best mean. Reported as mean, s.d.,
95% interval and P(floor = 0) over 2,000 random partitions; the paper's fixed partition
(original 8 seeds = truth) is reported alongside.
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = os.path.join(ROOT, "benchmarks")
out = {}
rng = np.random.default_rng(2026)
for d in ("digits", "letter", "fashion"):
    v = np.concatenate([np.load(f"{B}/mlp_{d}.npz")["val"], np.load(f"{B}/mlp_{d}_extra.npz")["val"]], 1)
    f = []
    for _ in range(2000):
        perm = rng.permutation(24)
        tr, se = v[:, perm[:8]].mean(1), v[:, perm[8:]].mean(1)
        f.append(100 * (tr.max() - tr[se.argmax()]))
    f = np.array(f)
    tr, se = v[:, :8].mean(1), v[:, 8:].mean(1)
    all24 = v.mean(1)
    out[d] = dict(fixed=float(100 * (tr.max() - tr[se.argmax()])), mean=float(f.mean()), sd=float(f.std()),
                  q025=float(np.quantile(f, 0.025)), q975=float(np.quantile(f, 0.975)), p_zero=float((f < 1e-9).mean()),
                  opt8_rank_in_24=int((all24 > all24[tr.argmax()]).sum() + 1))
    print(d, {k: round(x, 3) for k, x in out[d].items()})
out["mean_over_landscapes"] = float(np.mean([out[d]["mean"] for d in ("digits", "letter", "fashion")]))
json.dump(out, open(os.path.join(ROOT, "results", "floor_resplit.json"), "w"), indent=1)
print(out["mean_over_landscapes"])
