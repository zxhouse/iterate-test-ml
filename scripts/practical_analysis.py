"""Practical gains on the held-out MLP landscapes: training runs saved to reach a target regret,
chance of shipping one of the ten best networks, test-accuracy gain and reliability of the reported accuracy.

python scripts/practical_analysis.py  -> results/table_practical_*.csv, results/practical_numbers.json,
                                         figures/fig6_practical.pdf
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from dtml.landscape import load_all  # noqa: E402
from make_figures import C  # noqa: E402  (also sets the shared rcParams)

RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "figures")
MLP = ["MLP-digits", "MLP-letter", "MLP-fashion"]
RNG = np.random.default_rng(0)
NBOOT = 1000


def load():
    P = pd.read_csv(os.path.join(RES, "policies.csv"))
    X = pd.read_csv(os.path.join(RES, "practical.csv"))
    P = pd.concat([P, X], ignore_index=True)
    P = P[P.landscape.isin(MLP)]
    U = {L.name: np.sort(L.U)[::-1] for L in load_all() if L.name in MLP}
    rows = []
    for base in ("rs", "rea", "tpe"):
        for var, pol, rule in [("single", base, "mean"), ("lcb", base, "lcb"), ("gate", base + "_adapt", "mean"),
                               ("top5", base + "_top5", "mean")]:
            if base == "rs" and var == "lcb":
                continue  # every configuration of random search has a single run
            d = P[P.policy == pol]
            for _, r in d.iterrows():
                u = r[f"U_{rule}"]
                rows.append(dict(base=base, var=var, t=int(r.t), landscape=r.landscape, seed=int(r.seed),
                                 reg=100 * (r.Ustar - u), dreg=100 * (r.Dstar - r[f"D_{rule}"]),
                                 over=100 * (r[f"belief_{rule}"] - u), top10=float(u >= U[r.landscape][9] - 1e-12),
                                 dstar=100 * r.Dstar))
    return pd.DataFrame(rows).drop_duplicates(["base", "var", "t", "landscape", "seed"])


def curve(d):
    """mean over landscapes of the mean over seeds, per budget"""
    return d.groupby(["t", "landscape"]).reg.mean().groupby("t").mean().sort_index()


def runs_to(cur, target):
    """smallest budget at which the (linearly interpolated) curve first reaches target"""
    t, v = cur.index.values.astype(float), cur.values
    for i in range(len(t)):
        if v[i] <= target:
            if i == 0:
                return t[0]
            return t[i - 1] + (t[i] - t[i - 1]) * (v[i - 1] - target) / (v[i - 1] - v[i])
    return np.nan


def boot(d):
    out = []
    for _ in range(NBOOT):
        parts = []
        for ls, g in d.groupby("landscape"):
            seeds = g.seed.unique()
            pick = RNG.choice(seeds, len(seeds))
            parts.append(pd.concat([g[g.seed == s] for s in pick]).assign(seed=lambda x: np.arange(len(x)) // 10**9))
        out.append(pd.concat(parts))
    return out


def savings(D):
    rows = []
    for base in ("rs", "rea", "tpe"):
        ref = curve(D[(D.base == base) & (D["var"] == "single")])
        for B0 in (300, 500, 1000):
            target = ref.loc[B0]
            for var in ("top5", "lcb", "gate"):
                d = D[(D.base == base) & (D["var"] == var)]
                if not len(d):
                    continue
                cur = curve(d)
                b = runs_to(cur, target)
                # bootstrap over seeds (paired seeds within landscape for reference and remedy)
                bs = []
                for _ in range(300):
                    cr, cv = [], []
                    for ls in MLP:
                        s = d[d.landscape == ls].seed.unique()
                        pick = RNG.choice(s, len(s))
                        rr = D[(D.base == base) & (D["var"] == "single") & (D.landscape == ls)]
                        gr = rr.groupby(["t", "seed"]).reg.mean().unstack()
                        gv = d[d.landscape == ls].groupby(["t", "seed"]).reg.mean().unstack()
                        cr.append(gr.reindex(columns=pick).mean(axis=1))
                        cv.append(gv.reindex(columns=pick).mean(axis=1))
                    rc = pd.concat(cr, axis=1).mean(axis=1)
                    vc = pd.concat(cv, axis=1).mean(axis=1).dropna()
                    bs.append(runs_to(vc, rc.loc[B0]))
                bs = np.array(bs, float)
                lo, hi = np.nanpercentile(bs, [2.5, 97.5]) if np.isfinite(bs).any() else (np.nan, np.nan)
                rows.append(dict(base=base, var=var, B0=B0, target=round(target, 3), runs=b,
                                 runs_lo=lo, runs_hi=hi, saving=1 - b / B0, saving_lo=1 - hi / B0,
                                 saving_hi=1 - lo / B0, never=np.mean(~np.isfinite(bs))))
    return pd.DataFrame(rows)


def at_budget(D):
    rows = []
    for (base, var, t), d in D.groupby(["base", "var", "t"]):
        if t not in (300, 1000):
            continue
        m = d.groupby("landscape")[["reg", "dreg", "over", "top10", "dstar"]].mean().mean()
        absover = d.assign(a=d.over.abs()).groupby("landscape").a.mean().mean()
        p05 = d.assign(a=(d.over > 0.5).astype(float)).groupby("landscape").a.mean().mean()
        rows.append(dict(base=base, var=var, t=t, reg=m.reg, dreg=m.dreg, top10=m.top10, over=m.over,
                         absover=absover, p_over05=p05, n=len(d)))
    return pd.DataFrame(rows)


def hpob():
    H = pd.read_csv(os.path.join(RES, "hpob.csv"))
    H = H[H.t == 200]
    H["over"] = 100 * (H.belief_mean - H.U_mean)
    rows = []
    for p, d in H.groupby("policy"):
        d = d.assign(ds=d.landscape.str.replace(r"-f\d$", "", regex=True))
        rows.append(dict(policy=p, over=d.groupby("ds").over.mean().mean(),
                         p_over1=d.assign(a=(d.over > 1).astype(float)).groupby("ds").a.mean().mean(),
                         absover=d.assign(a=d.over.abs()).groupby("ds").a.mean().mean()))
    return pd.DataFrame(rows)


def figure(D, A):
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.35), gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
    lab = {"single": "one run per configuration", "top5": "+ final top-5 re-training", "lcb": "+ LCB shipping",
           "gate": "+ evidence gate"}
    sty = {"single": ("--", C[7]), "top5": ("-.", C[0]), "lcb": (":", C[2]), "gate": ("-", C[1])}
    for ax, base, title in [(axs[0], "rea", "(a) REA"), (axs[1], "tpe", "(b) TPE")]:
        ref = curve(D[(D.base == base) & (D["var"] == "single")])
        for var in ("single", "top5", "lcb", "gate"):
            cur = curve(D[(D.base == base) & (D["var"] == var)])
            cur = cur[cur.index >= 50]
            ls, c = sty[var]
            ax.plot(cur.index, cur.values, ls=ls, color=c, marker="o", ms=2.2, label=lab[var])
        tgt = ref.loc[1000]
        ax.axhline(tgt, color="#8a8a84", lw=0.7, ls=(0, (1, 2)))
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_xticks([50, 100, 200, 300, 500, 1000])
        ax.set_xticklabels(["50", "100", "200", "300", "500", "1000"])
        ax.set_xlabel("Training runs (count)")
        ax.set_ylabel("Regret of shipped network (pp)")
        ax.set_ylim(0, 1.6)
        ax.set_title(title, loc="left")
    axs[0].legend(loc="upper right", frameon=False)
    ax = axs[2]
    w = 0.2
    for i, var in enumerate(("single", "top5", "lcb", "gate")):
        for j, base in enumerate(("rs", "rea", "tpe")):
            a = A[(A.base == base) & (A["var"] == var) & (A.t == 300)]
            if not len(a):
                continue
            ax.bar(j + (i - 1.5) * w, 100 * a.top10.iloc[0], width=w * 0.92, color=sty[var][1],
                   label=lab[var] if j == 1 else None)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Random search", "REA", "TPE"])
    ax.set_xlabel("Proposal mechanism")
    ax.set_ylabel("Shipped one of 10 best networks (%)")
    ax.set_ylim(0, 100)
    ax.set_title("(c) Top-10 network shipped at 300 runs", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig6_practical.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, "fig6_practical.png"), bbox_inches="tight", dpi=200)


def main():
    D = load()
    if "--fig" in sys.argv:
        figure(D, pd.read_csv(os.path.join(RES, "table_practical_budget.csv")))
        return
    S = savings(D)
    A = at_budget(D)
    Hb = hpob()
    S.round(4).to_csv(os.path.join(RES, "table_practical_savings.csv"), index=False)
    A.round(4).to_csv(os.path.join(RES, "table_practical_budget.csv"), index=False)
    Hb.round(4).to_csv(os.path.join(RES, "table_practical_hpob.csv"), index=False)
    figure(D, A)
    print(S.round(3).to_string())
    print(A.round(3).to_string())
    print(Hb.round(3).to_string())


if __name__ == "__main__":
    main()
