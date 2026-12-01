"""Produce all figures, summary tables and numbers from results/*.csv.

python scripts/make_figures.py   -> figures/*.pdf|png, results/numbers.json, results/table_*.csv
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
from dtml.landscape import load_all  # noqa: E402

RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
NUM = {}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 7,
    "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.3, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "lines.linewidth": 1.4,
    "axes.grid": True, "grid.color": "#e4e4e0", "grid.linewidth": 0.5, "axes.axisbelow": True,
})
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK2 = "#5f5e5a"
POL = {  # policy -> (label, colour, marker, linestyle)
    "rea_adapt": ("REA + gate", C[1], "s", "-"),
    "rea": ("REA", C[1], "s", "--"),
    "loop": ("Iterate–test loop", C[2], "^", "-"),
    "rs": ("Random search", C[3], "v", "--"),
    "ls": ("Local search", C[4], "D", "--"),
    "tpe": ("TPE", C[5], "P", "--"),
    "ucb": ("UCB re-testing", C[6], "X", "-"),
    "rs_adapt": ("Random search + gate", C[3], "v", "-"),
    "tpe_adapt": ("TPE + gate", C[5], "P", "-"),
    "rea_adapt_z2": ("REA + gate (z = 2)", "#8fb7e8", "o", ":"),
    "rea_rt": ("REA + fixed 60% re-tests", "#8a8a84", "h", ":"),
    "rea_top5": ("REA, then top-5 re-trained", C[1], "s", "-."),
    "rs_top5": ("Random search, then top-5 re-trained", C[3], "v", "-."),
    "tpe_top5": ("TPE, then top-5 re-trained", C[5], "P", "-."),
    "rea_adapt_n2": ("REA + gate (min. 2 runs)", C[1], "s", ":"),
    "loop_noscreen": ("Loop without screening", "#b5b4ad", "<", ":"),
}
LORDER = ["MLP-digits", "MLP-letter", "MLP-fashion", "NB201-cifar10", "NB201-cifar100", "NB201-ImageNet16-120"]
LLAB = {"MLP-digits": "MLP · Digits", "MLP-letter": "MLP · Letter", "MLP-fashion": "MLP · Fashion-MNIST",
        "NB201-cifar10": "NB201 · CIFAR-10", "NB201-cifar100": "NB201 · CIFAR-100",
        "NB201-ImageNet16-120": "NB201 · ImageNet16-120"}


def ci(x):
    x = np.asarray(x, float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name.replace(".pdf", ".png")), bbox_inches="tight", dpi=200)
    plt.close(fig)


def add_regret(df):
    df = df.copy()
    for r in ("mean", "eb", "lcb"):
        df[f"reg_{r}"] = 100 * (df["Ustar"] - df[f"U_{r}"])
        df[f"over_{r}"] = 100 * (df[f"belief_{r}"] - df[f"U_{r}"])
        df[f"dreg_{r}"] = 100 * (df["Dstar"] - df[f"D_{r}"])
    df["reg_found"] = 100 * (df["Ustar"] - df["found"])
    df["sel_loss"] = df["reg_mean"] - df["reg_found"]
    return df


# ------------------------------------------------------------------ Figure 1
def fig1(Ls):
    S = pd.DataFrame([L.summary() for L in Ls]).set_index("name").loc[LORDER]
    S["rho"] = S["seed_sd_top5"] / S["Usd_top5"]
    S.to_csv(os.path.join(RES, "table_landscapes.csv"))
    NUM["landscapes"] = S.round(5).to_dict(orient="index")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.25), gridspec_kw=dict(width_ratios=[1.1, 1.1, 1.05]))
    for ax, name in zip(axs[:2], ["MLP-fashion", "NB201-cifar100"]):
        L = next(l for l in Ls if l.name == name)
        o = np.argsort(-L.U)[:40]
        x = np.arange(1, 41)
        ax.errorbar(x, 100 * L.U[o], yerr=100 * np.nan_to_num(L.seed_sd[o], nan=np.nanmedian(L.seed_sd[o])),
                    fmt="o", ms=2.8, color=C[0], ecolor="#9fc2ec", elinewidth=0.9, capsize=0,
                    label="mean ± 1 s.d. over seeds")
        ax.set_xlabel("Rank of configuration by utility (1 = optimum)")
        ax.set_ylabel("Validation accuracy (%)")
        ax.set_title(f"{LLAB[name]}: top 40 of {L.n:,}", loc="left")
        ax.set_xticks([1, 10, 20, 30, 40])
        ax.legend(loc="upper right", frameon=False)
    ax = axs[2]
    within = {}
    for L in Ls:
        sd = L.summary()["seed_sd_top5"]
        within[L.name] = ((L.U >= L.Ustar - sd).sum(), (L.U >= L.Ustar - 2 * sd).sum())
    S["within1"] = [within[n][0] for n in S.index]
    S["within2"] = [within[n][1] for n in S.index]
    y = np.arange(len(S))[::-1]
    ax.barh(y + 0.17, S["within1"], height=0.32, color=C[0], label="within 1 seed s.d.")
    ax.barh(y - 0.17, S["within2"], height=0.32, color=C[1], label="within 2 seed s.d.")
    for yi, v1, v2 in zip(y, S["within1"], S["within2"]):
        ax.text(v1 + 1, yi + 0.17, f"{v1}", va="center", fontsize=6, color="#2b2b29")
        ax.text(v2 + 1, yi - 0.17, f"{v2}", va="center", fontsize=6, color="#2b2b29")
    ax.set_yticks(y)
    ax.set_yticklabels([LLAB[n].replace(" · ", "\n") for n in S.index], fontsize=6)
    ax.set_xlabel("Configurations near the optimum (count)")
    ax.set_title("Rivals indistinguishable from the optimum", loc="left")
    ax.set_xlim(0, S["within2"].max() * 1.2)
    ax.legend(frameon=False, loc="center right", fontsize=6)
    for a, l in zip(axs, "abc"):
        a.text(-0.16, 1.07, l, transform=a.transAxes, fontsize=9, fontweight="bold")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig1_landscapes.pdf")


# ------------------------------------------------------------------ Figure 2
def fig2(P, floor):
    """Rows: proposal mechanism; columns: MLP (independent ground truth) and NB201 (circular)."""
    mechs = [("rs", "Random search"), ("rea", "REA"), ("tpe", "TPE")]
    fams = [("MLP", "MLP landscapes (independent truth)"), ("NB201", "NAS-Bench-201 (stored-run truth)")]
    P = P.copy()
    P["fam"] = np.where(P.landscape.str.startswith("MLP"), "MLP", "NB201")
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 3.9), sharex=True)
    for i, (fk, ftitle) in enumerate(fams):
        for j, (m, mlab) in enumerate(mechs):
            ax = axs[i, j]
            for suffix, lab, col, mk, ls in [("", "one run per configuration", C[1], "s", "--"),
                                              ("_top5", "+ top-5 re-trained (last 20%)", C[0], "D", "-."),
                                              ("_adapt", "+ evidence gate", C[2], "o", "-")]:
                b = P[(P.fam == fk) & (P.policy == m + suffix)]
                g = b.groupby(["t", "landscape"]).reg_mean.mean().groupby(level=0)
                mean, c = g.mean(), g.apply(lambda x: ci(x) if len(x) > 1 else 0)
                # CI across runs pooled within family
                cc = b.groupby("t").reg_mean.apply(ci) / np.sqrt(b.landscape.nunique())
                ax.plot(mean.index, mean.values, color=col, marker=mk, ms=3, ls=ls, label=lab)
                ax.fill_between(mean.index, mean - cc.reindex(mean.index), mean + cc.reindex(mean.index),
                                color=col, alpha=0.12, lw=0)
            if fk == "MLP":
                fl = np.mean([floor[n] for n in floor if n.startswith("MLP")])
                ax.axhline(fl, color=INK2, lw=0.8, ls=":", label="floor: best on the 16 search seeds")
            ax.set_xscale("log")
            ax.set_xticks([25, 100, 300, 1000])
            ax.set_xticklabels(["25", "100", "300", "1000"])
            ax.set_ylim(bottom=0)
            ax.set_title(f"{mlab} · {'MLP' if fk == 'MLP' else 'NB201'}", loc="left")
            if j == 0:
                ax.set_ylabel("Regret of shipped (pp)")
            if i == 1:
                ax.set_xlabel("Training runs (log scale)")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "fig2_regret.pdf")


# ------------------------------------------------------------------ Figure 3
def fig3(P):
    """Found vs shipped vs believed, budget 300, single-evaluation vs gated."""
    pols = ["rs", "ls", "rea", "tpe", "rea_top5", "rs_adapt", "rea_adapt", "tpe_adapt"]
    a = P[(P.t == 1000) & P.policy.isin(pols)]
    am = a[a.landscape.str.startswith("MLP")]
    g = am.groupby(["policy"]).agg(found=("reg_found", "mean"), sel=("sel_loss", "mean"),
                                  over=("over_mean", "mean")).reindex(pols)
    gl = a.groupby(["landscape", "policy"]).agg(found=("reg_found", "mean"), sel=("sel_loss", "mean"),
                                                over=("over_mean", "mean"), overc=("over_mean", ci)).reset_index()
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4), gridspec_kw=dict(width_ratios=[1, 1.25]))
    ax = axs[0]
    y = np.arange(len(pols))[::-1]
    ax.barh(y, g["found"], height=0.6, color=C[0], label="not found (discovery loss)")
    ax.barh(y, g["sel"], left=g["found"], height=0.6, color=C[1], label="found but not chosen (selection loss)")
    ax.set_yticks(y)
    ax.set_yticklabels([POL[p][0] for p in pols])
    ax.set_xlabel("Mean regret, MLP landscapes (pp)")
    fl = np.mean([FLOOR[n] for n in FLOOR if n.startswith("MLP")])
    ax.axvline(fl, color="#2b2b29", lw=0.8, ls=":")
    ax.text(fl + 0.005, len(pols) - 0.45, "floor", fontsize=5.8, color="#2b2b29")
    ax.set_title("Where the regret comes from (1,000 runs)", loc="left")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=5.8, ncol=1)
    ax.set_title("Where the regret comes from (MLP, 1,000 runs)", loc="left", pad=24)
    ax = axs[1]
    w = 0.1
    x = np.arange(len(LORDER))
    for i, p in enumerate(pols):
        b = gl[gl.policy == p].set_index("landscape").reindex(LORDER)
        lab, col, mk, ls = POL[p]
        ax.bar(x + (i - 3.5) * w, b["over"], width=w * 0.92, color=col, label=lab, yerr=b["overc"],
               hatch="////" if p in ("rs", "ls", "rea", "tpe") else None, edgecolor="white", linewidth=0.3,
               error_kw=dict(elinewidth=0.6, ecolor="#555"))
    ax.axhline(0, color="#2b2b29", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(["Digits\n(MLP)", "Letter\n(MLP)", "Fashion\n(MLP)", "CIFAR-10\n(NB201)",
                        "CIFAR-100\n(NB201)", "IN16-120\n(NB201)"], fontsize=6)
    ax.set_ylabel("Observed mean − utility (pp)")
    ax.set_title("Winner's curse at 1,000 runs", loc="left", pad=24)
    ax.legend(frameon=False, ncol=4, fontsize=5.6, loc="lower left", bbox_to_anchor=(0, 1.0),
              handlelength=1.2, columnspacing=0.8)
    for a_, l in zip(axs, "ab"):
        a_.text(-0.17 if l == "b" else -0.42, 1.2, l, transform=a_.transAxes, fontsize=9, fontweight="bold")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig3_curse.pdf")
    NUM["decomp_1000"] = g.round(3).to_dict(orient="index")
    NUM["over_1000"] = gl.round(3).to_dict(orient="records")


# ------------------------------------------------------------------ Figure 4
def fig4(A, Ls):
    A = A.copy()
    A["fam"] = np.where(A.arm.str.startswith("loop"), "loop", "rea")
    g = (A.groupby(["landscape", "noise_mult", "fam", "new_share"])
         .agg(reg=("reg_mean", "mean"), c=("reg_mean", ci)).reset_index())
    # optimum share vs rho
    S = {L.name: L.summary() for L in Ls}
    rows = []
    for (name, m, fam), b in g.groupby(["landscape", "noise_mult", "fam"]):
        rho = m * S[name]["seed_sd_top5"] / S[name]["Usd_top5"]
        best = b.loc[b.reg.idxmin()]
        once = b[b.new_share == 1.0].reg.values
        rows.append(dict(landscape=name, noise_mult=m, fam=fam, rho=rho, best_share=best.new_share,
                         best_reg=best.reg, once_reg=once[0] if len(once) else np.nan,
                         once_is_worst=bool(len(once) and once[0] >= b.reg.max() - 1e-12),
                         gain_vs_once=(once[0] - best.reg) if len(once) else np.nan))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(RES, "table_allocation_optimum.csv"), index=False)
    NUM["allocation"] = dict(
        n_cells=len(R), once_worst=int(R.once_is_worst.sum()),
        once_not_best=int((R.best_share < 1).sum()),
        rho_min_once_worst=float(R[R.once_is_worst].rho.min()),
        rho_max_once_not_worst=float(R[~R.once_is_worst].rho.max()),
        gain_vs_once_median=float(R.gain_vs_once.median()), gain_vs_once_max=float(R.gain_vs_once.max()),
        best_share_range=[float(R.best_share.min()), float(R.best_share.max())],
        spearman_rho_vs_share=float(pd.Series(R.rho).rank().corr(pd.Series(R.best_share).rank())),
        measured_noise=dict(
            once_best=int(((R.noise_mult == 1) & (R.best_share >= 1)).sum()),
            once_worst=int(((R.noise_mult == 1) & R.once_is_worst).sum()),
            gain_median=float(R[R.noise_mult == 1].gain_vs_once.median()),
            best_share_range=[float(R[R.noise_mult == 1].best_share.min()), float(R[R.noise_mult == 1].best_share.max())]),
        within_landscape_decrease=int(sum(
            (b.sort_values("noise_mult").best_share.iloc[-1] < b.sort_values("noise_mult").best_share.iloc[0])
            for _, b in R.groupby(["landscape", "fam"]))),
        within_landscape_equal=int(sum(
            (b.sort_values("noise_mult").best_share.iloc[-1] == b.sort_values("noise_mult").best_share.iloc[0])
            for _, b in R.groupby(["landscape", "fam"]))))
    fig = plt.figure(figsize=(7.2, 3.5))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.25])
    show = ["MLP-digits", "MLP-letter", "MLP-fashion"]
    for j, name in enumerate(show):
        for i, fam in enumerate(["rea", "loop"]):
            ax = fig.add_subplot(gs[i, j])
            for k, m in enumerate([1.0, 2.0, 4.0]):
                b = g[(g.landscape == name) & (g.noise_mult == m) & (g.fam == fam)].sort_values("new_share")
                ax.errorbar(100 * b.new_share, b.reg, yerr=b.c, color=C[k], marker="os^"[k], ms=2.8,
                            capsize=0, elinewidth=0.7, lw=1.1, label=f"seed noise ×{m:g}")
                best = b.loc[b.reg.idxmin()]
                ax.plot(100 * best.new_share, best.reg, "o", mfc="none", mec="#2b2b29", ms=6.5, mew=0.8)
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(
                lambda v, _: f"{v:g}" if f"{v:.1e}"[0] in "25" else ""))
            ax.tick_params(axis="y", which="minor", labelsize=5.5)
            ax.set_xlim(0, 105)
            lo_, hi_ = ax.get_ylim()
            if hi_ / max(lo_, 1e-9) > 60:
                ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_xticks([0, 20, 40, 60, 80, 100])
            short = {"MLP-fashion": "Fashion-MNIST", "MLP-digits": "Digits", "MLP-letter": "Letter"}[name]
            ax.set_title(("REA · " if fam == "rea" else "Loop · ") + short, loc="left", fontsize=6.4)
            if j == 0:
                ax.set_ylabel("Regret at 300 runs (pp, log)")
            if i == 1:
                ax.set_xlabel("New configurations (% of runs)")
            if i == 0 and j == 0:
                ax.legend(frameon=False, loc="upper left", fontsize=5.6)
                ax.text(-0.33, 1.1, "a", transform=ax.transAxes, fontsize=9, fontweight="bold")
    ax = fig.add_subplot(gs[:, 3])
    # connect the three noise levels of the same landscape and strategy
    for (name, fam), q in R.groupby(["landscape", "fam"]):
        q = q.sort_values("noise_mult")
        ax.plot(q.rho, 100 * q.best_share, color="#b4b2a9", lw=0.6, ls="-" if fam == "rea" else "--", zorder=0)
    for fam, mk, lab in [("rea", "s", "REA"), ("loop", "^", "Loop")]:
        r = R[R.fam == fam]
        for worst, col in [(True, C[1]), (False, C[0])]:
            q = r[r.once_is_worst == worst]
            ax.scatter(q.rho, 100 * q.best_share, marker=mk, s=18, color=col, edgecolor="white", linewidth=0.4,
                       label=f"{lab}: evaluating once is {'the worst' if worst else 'not the worst'}")
    ax.set_xscale("log")
    ax.set_xticks([0.3, 1, 3, 10])
    ax.set_xticklabels(["0.3", "1", "3", "10"])
    ax.set_ylim(0, 100)
    ax.set_xlabel("Noise-to-gap ratio ρ (log scale)")
    ax.set_ylabel("Best share of new configurations (% of runs)")
    ax.set_title("Optimal allocation vs. ρ (36 cells)", loc="left", fontsize=6.6)
    ax.legend(frameon=False, fontsize=5.4, loc="lower left")
    ax.text(-0.25, 1.05, "b", transform=ax.transAxes, fontsize=9, fontweight="bold")
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    save(fig, "fig4_allocation.pdf")
    return R


# ------------------------------------------------------------------ Figure 5
def edfig1(B, H):
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4))
    B = B.copy()
    base = B[B.bias_over_sigma == 0].groupby(["landscape", "policy", "noise_mult"]).reg_mean.mean()
    B["dreg"] = B.reg_mean - B.set_index(["landscape", "policy", "noise_mult"]).index.map(base)
    for ax, pol in zip(axs[:2], ["loop", "rea_adapt"]):
        for k, m in enumerate([1.0, 2.0]):
            b = B[(B.policy == pol) & (B.noise_mult == m) & B.landscape.str.startswith("MLP")].groupby(
                ["bias_over_sigma", "landscape"]).dreg.mean()
            g = b.groupby(level=0).agg(["mean", ci])
            ax.errorbar(g.index, g["mean"], yerr=g["ci"], color=C[k], marker="os"[k], ms=3, capsize=0,
                        elinewidth=0.7, label=f"seed noise ×{m:g}")
        ax.axvline(1, color=INK2, lw=0.8, ls="--")
        ax.axhline(0, color="#2b2b29", lw=0.6)
        ax.set_xscale("symlog", linthresh=0.5)
        ax.set_xticks([0, 0.5, 1, 2, 4, 8])
        ax.set_xticklabels(["0", "0.5", "1", "2", "4", "8"])
        ax.set_xlabel("Bias b on favourite's re-tests (units of σ)")
        ax.set_ylabel("Extra regret vs. b = 0 (pp)")
        ax.set_title(f"{POL[pol][0]} (500 runs)", loc="left")
        ax.legend(frameon=False, loc="upper left")
    ax = axs[2]
    for pol in ["rs", "rea", "loop", "rea_adapt"]:
        h = H[(H.policy == pol) & H.landscape.str.startswith("NB201")]
        if not len(h):
            continue
        g = h.groupby(["t", "landscape"]).lo_mean.mean().groupby(level=0).mean()
        col = {"rs": C[3], "rea": C[1], "loop": C[2], "rea_adapt": C[0]}[pol]
        mk = {"rs": "v", "rea": "s", "loop": "^", "rea_adapt": "o"}[pol]
        ax.plot(g.index, 100 * g.values, color=col, marker=mk, ms=3, ls=POL[pol][3], label=POL[pol][0])
    ax.set_xscale("log")
    ax.set_xticks([50, 100, 1000, 10000])
    ax.set_xticklabels(["50", "100", "1,000", "10,000"])
    ax.set_ylim(0, 100)
    ax.set_xlabel("Training runs spent (evaluations)")
    ax.set_ylabel("Shipped is a local optimum (% of runs)")
    ax.set_title("Convergence (NAS-Bench-201)", loc="left")
    ax.legend(frameon=False, fontsize=5.6, loc="upper left")
    for a_, l in zip(axs, "abc"):
        a_.text(-0.2 if l != "c" else -0.34, 1.07, l, transform=a_.transAxes, fontsize=9, fontweight="bold")
    fig.tight_layout(w_pad=1.0)
    save(fig, "edfig1_bias_convergence.pdf")
    tab = B.groupby(["policy", "noise_mult", "bias_over_sigma"]).dreg.agg(["mean", ci]).round(3)
    tab.to_csv(os.path.join(RES, "table_bias.csv"))
    NUM["bias"] = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in tab["mean"].to_dict().items()}
    hz = H.groupby(["policy", "t"]).agg(lo=("lo_mean", "mean"), flo=("found_is_lo", "mean"),
                                       reg=("reg_mean", "mean"), found=("reg_found", "mean"),
                                       lcb=("reg_lcb", "mean")).round(3)
    hz.to_csv(os.path.join(RES, "table_horizon.csv"))
    hl = H.groupby(["policy", "landscape", "t"]).agg(lo=("lo_mean", "mean"), reg=("reg_mean", "mean"),
                                                    found=("reg_found", "mean")).round(3)
    hl.to_csv(os.path.join(RES, "table_horizon_by_landscape.csv"))
    NUM["horizon"] = {f"{k[0]}|{k[1]}": v for k, v in hz.to_dict(orient="index").items()}



# ------------------------------------------------------------------ Figure 5: benchmark circularity
HB_LAB = {"rs": "RS", "rs_adapt": "RS+gate", "rs_top5": "RS+top-5", "rea": "REA", "rea_adapt": "REA+gate",
          "rea_top5": "REA+top-5", "ls": "LS", "loop": "Loop", "ucb": "UCB", "tpe": "TPE", "tpe_adapt": "TPE+gate",
          "tpe_top5": "TPE+top-5", "smac": "SMAC3", "gpbo": "GP-BO"}
SINGLE = {"rs", "rea", "ls", "tpe"}


def hpob_tables(Hb):
    Hb = Hb.copy()
    Hb["reg_ho"] = 100 * (Hb.Ustar - Hb.U_mean)
    Hb["reg_bm"] = 100 * (Hb.Ualt_star - Hb.Ualt_mean)
    Hb["over_ho"] = 100 * (Hb.belief_mean - Hb.U_mean)
    Hb["over_bm"] = 100 * (Hb.belief_mean - Hb.Ualt_mean)
    Hb["ds"] = Hb.landscape.str.extract(r"HPOB-(.+)-f\d")[0]
    a = Hb[Hb.t == 200]
    # mean over datasets of per-dataset means (each dataset: 5 folds)
    per = a.groupby(["policy", "ds"])[["reg_ho", "reg_bm", "over_ho", "over_bm", "stale_share", "n_mean", "n_tested"]].mean()
    g = per.groupby(level=0).mean()
    gci = per.groupby(level=0).agg(lambda x: 1.96 * x.std(ddof=1) / np.sqrt(len(x)))
    g["reg_ho_ci"], g["reg_bm_ci"] = gci["reg_ho"], gci["reg_bm"]
    g["n_runs"] = a.groupby("policy").size()
    g["rank_ho"] = g.reg_ho.rank()
    g["rank_bm"] = g.reg_bm.rank()
    g = g.sort_values("reg_ho")
    g.round(4).to_csv(os.path.join(RES, "table_hpob.csv"))
    from scipy.stats import kendalltau
    tau = kendalltau(g.reg_ho, g.reg_bm)
    # per-dataset winner under each scoring
    w_ho = per.reg_ho.unstack(0).idxmin(axis=1)
    w_bm = per.reg_bm.unstack(0).idxmin(axis=1)
    NUM["hpob"] = dict(table=g.round(4).to_dict(orient="index"), kendall_tau=float(tau.statistic), tau_p=float(tau.pvalue),
                       winners_ho=w_ho.to_dict(), winners_bm=w_bm.to_dict(),
                       winner_changes=int((w_ho != w_bm).sum()),
                       single_vs_retest_ho=float(g.loc[[p for p in g.index if p in SINGLE], "reg_ho"].mean()),
                       single_vs_retest_bm=float(g.loc[[p for p in g.index if p in SINGLE], "reg_bm"].mean()))
    # policies at 100 runs as well
    b = Hb[Hb.t == 100].groupby(["policy", "ds"])[["reg_ho", "reg_bm", "over_ho", "over_bm"]].mean().groupby(level=0).mean()
    b.round(4).to_csv(os.path.join(RES, "table_hpob_100.csv"))
    return g


def fig5(Cdf, Hg=None):
    Cdf = Cdf.copy()
    k = Cdf.landscape.str.extract(r"circ(\d)")[0]
    Cdf["proto"] = np.where(k.notna(), "stored " + k.fillna("") + " runs", "held-out runs")
    Cdf["reg"] = 100 * (Cdf.Ustar - Cdf.U_mean)
    Cdf["over"] = 100 * (Cdf.belief_mean - Cdf.U_mean)
    a = Cdf[Cdf.t == 1000]
    protos = ["stored 2 runs", "stored 3 runs", "stored 8 runs", "held-out runs"]
    pols = [("rs", "Random search", C[3], "////"), ("rea", "REA", C[1], "////"), ("rs_adapt", "Random search + gate", C[3], None),
            ("rea_adapt", "REA + gate", C[1], None), ("rea_top5", "REA, then top-5 re-trained", C[0], None),
            ("ucb", "UCB re-testing", C[6], None)]
    g = a.groupby(["proto", "policy"])[["reg", "over"]].agg(["mean", ci])
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.8), gridspec_kw=dict(width_ratios=[1.15, 1.15, 0.9]))
    w = 0.13
    x = np.arange(len(protos))
    for ax, met, ylab, title in [(axs[0], "reg", "Regret of shipped (pp)", "Measured regret at 1,000 runs"),
                                 (axs[1], "over", "Observed mean − utility (pp)", "Measured overestimate at 1,000 runs")]:
        for i, (p, lab, col, hatch) in enumerate(pols):
            vals = [g.loc[(pr, p), (met, "mean")] for pr in protos]
            errs = [g.loc[(pr, p), (met, "ci")] for pr in protos]
            ax.bar(x + (i - 2.5) * w, vals, width=w * 0.92, color=col, hatch=hatch, edgecolor="white", linewidth=0.3,
                   yerr=errs, error_kw=dict(elinewidth=0.6, ecolor="#555"), label=lab)
        ax.axvspan(2.5, 3.5, color="#f1efe8", zorder=0)
        ax.set_xticks(x)
        ax.set_xticklabels(["Benchmark,\n2 stored runs", "Benchmark,\n3 stored runs", "Benchmark,\n8 stored runs",
                            "Held-out\nruns (truth)"], fontsize=6.2)
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left")
        ax.set_ylim(bottom=0)
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h_, l_, frameon=False, fontsize=5.6, ncol=6, loc="lower left", bbox_to_anchor=(0.04, -0.01),
               handlelength=1.6, columnspacing=1.0)
    for ax in axs[:2]:
        ax.set_xticklabels(["Bench.\n2 runs", "Bench.\n3 runs", "Bench.\n8 runs", "Held-out\nruns"], fontsize=5.8)
    ax = axs[2]
    if Hg is not None:
        G = Hg.sort_values("reg_ho", ascending=False)
        y = np.arange(len(G))
        for yi, (pol, r) in zip(y, G.iterrows()):
            col = C[1] if pol in SINGLE else C[0]
            ax.plot([r.reg_bm, r.reg_ho], [yi, yi], color="#c9c8c1", lw=1.0, zorder=1)
            ax.scatter(r.reg_bm, yi, s=14, facecolor="white", edgecolor=col, linewidth=0.9, zorder=3)
            ax.scatter(r.reg_ho, yi, s=14, color=col, zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels([HB_LAB.get(p_, p_) for p_ in G.index], fontsize=5.6)
        ax.set_xlim(0, max(G.reg_ho.max(), G.reg_bm.max()) * 1.1)
        ax.set_xlabel("Regret of shipped (pp)")
        ax.set_title("HPOBench MLP, 200 runs", loc="left")
        ax.scatter([], [], s=14, facecolor="white", edgecolor="#5f5e5a", label="benchmark-style")
        ax.scatter([], [], s=14, color="#5f5e5a", label="held-out runs")
        ax.legend(frameon=False, fontsize=5.2, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2,
                  handletextpad=0.2, columnspacing=0.8)
        ax.grid(axis="y", visible=False)
    for a_, l in zip(axs, "abc"):
        a_.text(-0.2 if l != "c" else -0.34, 1.07, l, transform=a_.transAxes, fontsize=9, fontweight="bold")
    fig.tight_layout(w_pad=1.0, rect=(0, 0.07, 1, 1))
    save(fig, "fig5_circularity.pdf")
    tab = a.groupby(["proto", "policy"])[["reg", "over"]].mean().round(3)
    tab.to_csv(os.path.join(RES, "table_circularity.csv"))
    NUM["circularity"] = {f"{k[0]}|{k[1]}": v for k, v in tab.to_dict(orient="index").items()}


def crossfit_tables(Cf, P):
    """Regret by truth fold: fold 0 from the main experiment, folds 1-2 from the cross-fit runs."""
    Cf = add_regret(Cf)
    Cf["fold"] = Cf.landscape.str.extract(r"cf(\d)")[0].astype(int)
    Cf["ds"] = Cf.landscape.str.extract(r"MLP-(\w+)-cf")[0]
    P0 = P[P.landscape.str.startswith("MLP") & ~P.policy.str.endswith("_lcb")].copy()
    P0["fold"] = 0
    P0["ds"] = P0.landscape.str.replace("MLP-", "")
    allf = pd.concat([P0, Cf], ignore_index=True)
    t = allf[allf.t == 1000].groupby(["fold", "policy", "ds"]).reg_mean.mean().groupby(level=[0, 1]).mean().unstack(0)
    t["mean"] = t.mean(1)
    t.round(4).to_csv(os.path.join(RES, "table_crossfit.csv"))
    st = Cf[Cf.t == 1000].groupby("policy").stale_share.mean().round(4)
    st.to_csv(os.path.join(RES, "table_stale_share.csv"))
    NUM["crossfit"] = t.round(4).to_dict(orient="index")
    NUM["stale_share_1000"] = st.to_dict()
    ov = allf[allf.t == 1000].groupby(["fold", "policy", "ds"]).over_mean.mean().groupby(level=[0, 1]).mean().unstack(0)
    ov.round(4).to_csv(os.path.join(RES, "table_crossfit_over.csv"))


# ------------------------------------------------------------------ Table 1
def table1(P):
    pols = ["rs", "rs_lcb", "rs_top5", "rs_adapt", "ls", "rea", "rea_lcb", "rea_top5", "rea_adapt", "rea_adapt_n2",
            "rea_adapt_z2", "rea_rt", "tpe", "tpe_lcb", "tpe_top5", "tpe_adapt", "loop", "loop_noscreen", "ucb"]
    rows = []
    for t in (100, 300, 1000):
        a = P[P.t == t]
        for p in pols:
            b = a[a.policy == p]
            row = dict(t=t, policy=p)
            for n in LORDER:
                x = b[b.landscape == n].reg_mean
                row[n] = x.mean()
                row[n + "_ci"] = ci(x)
            # paired difference vs REA across landscapes (mean of per-landscape means)
            rea = a[a.policy == "rea"].groupby("landscape").reg_mean.mean()
            me = b.groupby("landscape").reg_mean.mean()
            row["mean_all"] = me.reindex(LORDER).mean()
            row["wins_vs_rea"] = int((me.reindex(LORDER) < rea.reindex(LORDER)).sum())
            row["over_all"] = b.over_mean.mean()
            row["dreg_all"] = b.dreg_mean.mean()
            rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(RES, "table_policies.csv"), index=False)
    NUM["policies"] = T.round(3).to_dict(orient="records")
    # paired test REA+gate vs REA (seeds are paired across policies by construction of seeds)
    from scipy import stats
    out = {}
    for t in (100, 300, 1000):
        for p, base in [("rea_adapt", "rea"), ("rs_adapt", "rs"), ("tpe_adapt", "tpe"), ("loop", "rea"),
                        ("rea_rt", "rea"), ("rea_adapt", "tpe"), ("loop", "loop_noscreen")]:
            if True:
                d = []
                for n in LORDER:
                    x = P[(P.t == t) & (P.landscape == n) & (P.policy == p)].set_index("seed").reg_mean
                    y = P[(P.t == t) & (P.landscape == n) & (P.policy == base)].set_index("seed").reg_mean
                    j = x.index.intersection(y.index)
                    d.append(dict(landscape=n, diff=(x[j] - y[j]).mean(), ci=ci(x[j] - y[j]),
                                  p=stats.wilcoxon(x[j], y[j]).pvalue if len(j) > 5 and (x[j] != y[j]).any() else 1.0))
                out[f"{p}_vs_{base}@{t}"] = d
    NUM["paired"] = out
    fam = []
    for key in ["rea_adapt_vs_rea@1000", "rs_adapt_vs_rs@1000", "tpe_adapt_vs_tpe@1000"]:
        for d in out[key]:
            fam.append((key, d["landscape"], d["p"], d["diff"]))
    ps = np.array([f[2] for f in fam])
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    NUM["holm_primary"] = [dict(cmp=f[0], landscape=f[1], p=f[2], p_holm=float(a), diff=f[3]) for f, a in zip(fam, adj)]
    pd.DataFrame(NUM["holm_primary"]).to_csv(os.path.join(RES, "table_holm_primary.csv"), index=False)
    # primary family restricted to the held-out MLP landscapes (9 tests)
    fm = [f for f in fam if f[1].startswith("MLP")]
    ps = np.array([f[2] for f in fm]); order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run
    hm = pd.DataFrame([dict(cmp=f[0], landscape=f[1], p=f[2], p_holm=float(a), diff=f[3]) for f, a in zip(fm, adj)])
    hm.to_csv(os.path.join(RES, "table_holm_mlp.csv"), index=False)
    NUM["holm_mlp"] = hm.to_dict(orient="records")
    # rule choice: lcb / eb for single-evaluation policies
    sh = P[P.t == 300].groupby("policy")[["reg_mean", "reg_eb", "reg_lcb", "over_mean", "over_eb"]].mean().round(3)
    sh.to_csv(os.path.join(RES, "table_shipping_rules.csv"))
    NUM["shipping_rules_300"] = sh.to_dict(orient="index")
    ev = P[P.t.isin([300, 1000]) & ~P.policy.str.endswith("_lcb")].groupby(["t", "policy"]).agg(n_ship=("n_mean", "mean"), sel=("sel_loss", "mean"),
                                                         reg=("reg_mean", "mean"), over=("over_mean", "mean"),
                                                         distinct=("n_tested", "mean")).round(3)
    ev.to_csv(os.path.join(RES, "table_retest_usage.csv"))
    NUM["retest_usage"] = {f"{k[0]}|{k[1]}": v for k, v in ev.to_dict(orient="index").items()}
    dep = P[P.t == 300].groupby(["policy"]).agg(dreg=("dreg_mean", "mean"), reg=("reg_mean", "mean")).round(3)
    NUM["deploy_300"] = dep.to_dict(orient="index")
    return T


def noise_table(N):
    g = N.groupby(["noise_mult", "policy", "t"]).reg_mean.mean().unstack("policy").round(3)
    g.to_csv(os.path.join(RES, "table_noise.csv"))
    NUM["noise"] = {f"{k[0]}|{k[1]}": v for k, v in g.to_dict(orient="index").items()}


def main():
    Ls = load_all()
    fig1(Ls)
    P = add_regret(pd.read_csv(os.path.join(RES, "policies.csv")))
    lcb = P[P.policy.isin(["rs", "rea", "tpe"])].copy()
    for c in ("reg", "over", "dreg", "U", "D", "belief", "n", "lo"):
        lcb[f"{c}_mean"] = lcb[f"{c}_lcb"]
    lcb["sel_loss"] = lcb["reg_mean"] - lcb["reg_found"]
    lcb["policy"] = lcb["policy"] + "_lcb"
    P = pd.concat([P, lcb], ignore_index=True)
    global FLOOR
    FLOOR = {L.name: 100 * (L.Ustar - L.U[int(np.argmax(L._mu))]) for L in Ls}
    NUM["floor"] = FLOOR
    NUM["deploy_floor"] = float((100 * (P.Dstar - P.D_of_opt)).groupby(P.landscape).mean().mean())
    NUM["deploy_floor_by_landscape"] = (100 * (P.Dstar - P.D_of_opt)).groupby(P.landscape).mean().round(3).to_dict()
    table1(P)
    Q = P.copy()
    Q["fam"] = np.where(Q.landscape.str.startswith("MLP"), "MLP", "NB201")
    Q["excess"] = Q.reg_mean - Q.landscape.map(FLOOR)
    fam = (Q.groupby(["fam", "t", "policy"]).agg(reg=("reg_mean", "mean"), excess=("excess", "mean"),
                                                 found=("reg_found", "mean"), sel=("sel_loss", "mean"),
                                                 over=("over_mean", "mean"), dreg=("dreg_mean", "mean"))
           .round(4).reset_index())
    fam.to_csv(os.path.join(RES, "table_family.csv"), index=False)
    NUM["family"] = fam.to_dict(orient="records")
    fig2(P, FLOOR)
    fig3(P)
    if os.path.exists(os.path.join(RES, "allocation.csv")):
        A = add_regret(pd.read_csv(os.path.join(RES, "allocation.csv")))
        A["new_share"] = A.new_share.round(2)
        fig4(A, Ls)
    if os.path.exists(os.path.join(RES, "bias.csv")) and os.path.exists(os.path.join(RES, "horizon.csv")):
        H = pd.read_csv(os.path.join(RES, "horizon.csv"))
        if os.path.exists(os.path.join(RES, "horizon_single.csv")):
            H = pd.concat([H, pd.read_csv(os.path.join(RES, "horizon_single.csv"))])
        edfig1(add_regret(pd.read_csv(os.path.join(RES, "bias.csv"))), add_regret(H))
    Hg = None
    if os.path.exists(os.path.join(RES, "hpob.csv")):
        Hg = hpob_tables(pd.read_csv(os.path.join(RES, "hpob.csv")))
    if os.path.exists(os.path.join(RES, "circular.csv")):
        fig5(pd.read_csv(os.path.join(RES, "circular.csv")), Hg)
    if os.path.exists(os.path.join(RES, "crossfit.csv")):
        crossfit_tables(pd.read_csv(os.path.join(RES, "crossfit.csv")), P)
    if os.path.exists(os.path.join(RES, "mlp_bo.csv")):
        Bo = add_regret(pd.read_csv(os.path.join(RES, "mlp_bo.csv")))
        ref = P[P.landscape.str.startswith("MLP") & P.t.isin([100, 300])]
        both = pd.concat([ref, Bo], ignore_index=True)
        tb = both.groupby(["t", "policy", "landscape"]).agg(reg=("reg_mean", "mean"), over=("over_mean", "mean"),
                                                           dreg=("dreg_mean", "mean")).groupby(level=[0, 1]).mean().round(4)
        tb.to_csv(os.path.join(RES, "table_mlp_bo.csv"))
        NUM["mlp_bo"] = {f"{k[0]}|{k[1]}": v for k, v in tb.to_dict(orient="index").items()}
    if os.path.exists(os.path.join(RES, "noise.csv")):
        noise_table(add_regret(pd.read_csv(os.path.join(RES, "noise.csv"))))
    with open(os.path.join(RES, "numbers.json"), "w") as f:
        json.dump(NUM, f, indent=1, default=float)


if __name__ == "__main__":
    main()
