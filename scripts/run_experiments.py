"""Run the experiments of the paper. Each experiment writes one CSV in results/.

python scripts/run_experiments.py landscapes|policies|allocation|bias|horizon|noise [--runs N] [--procs P]
"""
import argparse
import itertools
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dtml.landscape import (load_all, load_mlp_holdout, load_mlp_circular, load_mlp_crossfit,  # noqa: E402
                            load_hpobench_nn, HPOBENCH_NN)
from dtml.policies import simulate  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
LS = None


def _init():
    global LS
    LS = {L.name: L for L in load_all()}
    for d in HPOBENCH_NN:
        for f in range(5):
            LS[f"HPOB-{d}-f{f}"] = (load_hpobench_nn, (d, f))  # loaded lazily (30,000 configurations)
    for d in ("digits", "letter", "fashion"):
        for f in (1, 2):
            LS[f"MLP-{d}-cf{f}"] = (load_mlp_crossfit, (d, f))
        L = load_mlp_holdout(d)
        LS[L.name] = L
        for k in (2, 3, 8):
            L = load_mlp_circular(d, k)
            LS[L.name] = L


def _job(args):
    lname, policy, budget, seed, cps, kw, tags, noise_mult = args
    if isinstance(LS[lname], tuple):
        fn, a = LS[lname]
        LS[lname] = fn(*a)
    L = LS[lname]
    L.noise_mult = noise_mult
    rows = simulate(L, policy, budget, seed, checkpoints=cps, **dict(kw))
    L.noise_mult = 1.0
    out = []
    for r in rows:
        r.update(landscape=lname, policy=policy, seed=seed, Ustar=L.Ustar, noise_mult=noise_mult,
                 Dstar=float(np.nanmax(L.D)), D_of_opt=float(L.D[L.argopt]), **dict(tags))
        out.append(r)
    return out


def run_jobs(jobs, procs, name):
    t = time.time()
    rows = []
    with Pool(procs, initializer=_init) as pool:
        for i, r in enumerate(pool.imap_unordered(_job, jobs, chunksize=4)):
            rows.extend(r)
            if i % 200 == 0:
                print(f"{name}: {i}/{len(jobs)} {time.time()-t:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, f"{name}.csv"), index=False)
    print(name, "done", len(df), f"{time.time()-t:.0f}s")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    _init()
    names = [n for n in LS if not n.endswith("-holdout") and "-circ" not in n and "-cf" not in n
             and not n.startswith("HPOB")]
    R = a.runs
    if a.exp == "landscapes":
        pd.DataFrame([L.summary() for n, L in LS.items() if n in names]).to_csv(os.path.join(RES, "landscapes.csv"), index=False)
        print(pd.read_csv(os.path.join(RES, "landscapes.csv")).T)
        return
    jobs = []
    if a.exp == "policies":
        cps = [25, 50, 100, 200, 300, 500, 1000]
        pols = ["rs", "rs_adapt", "rea", "rea_rt", "rea_adapt", "rea_adapt_z2", "rea_adapt_n2", "ls", "tpe", "tpe_adapt", "loop", "loop_noscreen", "ucb"]
        for n, p, s in itertools.product(names, pols, range(R)):
            rr = max(R // 5, 10) if p.startswith("tpe") else R
            if s >= rr:
                continue
            jobs.append((n, p, 1000, 10_000 + s, cps, (), (), 1.0))
        for n, p, b, s in itertools.product(names, ["rs_top5", "rea_top5", "tpe_top5"], [100, 300, 1000], range(R)):
            if p.startswith("tpe") and s >= max(R // 5, 10):
                continue
            jobs.append((n, p, b, 10_000 + s, [b], (), (), 1.0))
    elif a.exp == "practical":
        # dense budget grid for top-5 re-training (the other strategies record every checkpoint already)
        mlp = [n for n in names if n.startswith("MLP")]
        for n, p, b, s in itertools.product(mlp, ["rs_top5", "rea_top5"], [50, 150, 200, 400, 500, 700], range(R)):
            jobs.append((n, p, b, 10_000 + s, [b], (), (), 1.0))
        for n, b, s in itertools.product(mlp, [150, 200, 500], range(max(R // 5, 10))):
            jobs.append((n, "tpe_top5", b, 10_000 + s, [b], (), (), 1.0))
    elif a.exp == "allocation":
        for n, m, s in itertools.product(names, [1.0, 2.0, 4.0], range(R)):
            for k in [0.5, 1, 2, 3, 4, 5]:
                jobs.append((n, "loop", 300, 20_000 + s, [300], (("n_new", k), ("rotate", False)),
                             (("arm", f"loop_new{k}"), ("new_share", k / 5)), m))
            for sh in [0.0, 0.2, 0.4, 0.6, 0.8]:
                jobs.append((n, "rea_rt", 300, 20_000 + s, [300], (("retest_share", sh),),
                             (("arm", f"rea_rt{sh}"), ("new_share", 1 - sh)), m))
    elif a.exp == "bias":
        for n, m, s in itertools.product(names, [1.0, 2.0], range(R)):
            sig = LS[n].summary()["seed_sd_top5"] * m
            for bm in [0, 0.5, 1, 2, 4, 8]:
                for pol in ["loop", "rea_adapt"]:
                    jobs.append((n, pol, 500, 30_000 + s, [500], (("bias", bm * sig),),
                                 (("bias_over_sigma", bm), ("sigma", sig)), m))
    elif a.exp == "horizon":
        cps = [50, 100, 200, 500, 1000, 2000, 5000, 10000]
        for n, s in itertools.product(names, range(R)):
            for pol in ["loop", "rea_adapt"]:
                jobs.append((n, pol, 10000, 40_000 + s, cps, (), (), 1.0))
    elif a.exp == "hpob":
        fast = ["rs", "rs_adapt", "rs_top5", "rea", "rea_adapt", "rea_top5", "ls", "loop", "ucb"]
        for d, f in itertools.product(HPOBENCH_NN, range(5)):
            n = f"HPOB-{d}-f{f}"
            for p in fast:
                for s in range(R):
                    b = 200 if p.endswith("top5") else 300
                    jobs.append((n, p, b, 80_000 + 100 * f + s, [50, 100, 200, 300] if b == 300 else [200], (), (), 1.0))
            for p in ["tpe", "tpe_adapt", "tpe_top5"]:
                for s in range(2):
                    jobs.append((n, p, 200, 80_000 + 100 * f + s, [100, 200] if p != "tpe_top5" else [200], (), (), 1.0))
            for p in ["smac", "gpbo"]:
                jobs.append((n, p, 200, 80_000 + 100 * f, [100, 200], (), (), 1.0))
    elif a.exp == "mlp_bo":
        for n in [n for n in names if n.startswith("MLP")]:
            for s in range(10):
                jobs.append((n, "smac", 300, 10_000 + s, [100, 300], (), (), 1.0))
            for s in range(20):
                jobs.append((n, "gpbo", 300, 10_000 + s, [100, 300], (), (), 1.0))
    elif a.exp == "crossfit":
        pols = ["rs", "rs_adapt", "rs_top5", "rea", "rea_adapt", "rea_top5", "ls", "loop", "ucb", "tpe", "tpe_adapt", "tpe_top5"]
        for d, f, p in itertools.product(("digits", "letter", "fashion"), (1, 2), pols):
            rr = 7 if p.startswith("tpe") else R
            for s in range(rr):
                b = 1000
                cps = [1000] if p.endswith("top5") else [300, 1000]
                jobs.append((f"MLP-{d}-cf{f}", p, b, 90_000 + s, cps, (), (), 1.0))
    elif a.exp == "circular":
        cn = [n for n in LS if "-circ" in n] + [n for n in names if n.startswith("MLP")]
        for n, p, s in itertools.product(cn, ["rs", "rs_adapt", "rea", "rea_adapt", "rea_top5", "loop", "ucb"], range(R)):
            jobs.append((n, p, 1000, 70_000 + s, [300, 1000], (), (), 1.0))
    elif a.exp == "holdout":
        cps = [100, 300, 1000]
        hn = [n for n in LS if n.endswith("-holdout")]
        for n, p, s in itertools.product(hn, ["rs", "rs_adapt", "rea", "rea_adapt", "tpe", "tpe_adapt", "loop", "ucb"], range(R)):
            if p.startswith("tpe") and s >= max(R // 5, 10):
                continue
            jobs.append((n, p, 1000, 60_000 + s, cps, (), (), 1.0))
    elif a.exp == "horizon_single":
        cps = [50, 100, 200, 500, 1000, 2000, 5000, 10000]
        for n, s in itertools.product(names, range(R)):
            for pol in ["rea", "rs"]:
                jobs.append((n, pol, 10000, 40_000 + s, cps, (), (), 1.0))
    elif a.exp == "noise":
        cps = [100, 300, 1000]
        for n, m, p, s in itertools.product(names, [0.5, 1.0, 2.0, 4.0], ["rs", "rea", "rea_adapt", "loop"], range(R)):
            jobs.append((n, p, 1000, 50_000 + s, cps, (), (), m))
    else:
        raise SystemExit(a.exp)
    run_jobs(jobs, a.procs, a.exp)


if __name__ == "__main__":
    main()
