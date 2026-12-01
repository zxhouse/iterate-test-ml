"""Exhaustively enumerated design landscapes built from real training runs.

A landscape is a finite set of configurations (prototypes), each a vector of
categorical genes, together with a table of stored training outcomes: for every
configuration, the validation accuracy obtained with each of S independent seeds,
and the test accuracy of the same runs.

* The utility U(p) of configuration p is the mean validation accuracy over its
  stored seeds. A *test* (an evaluation) of p is one stored run drawn uniformly at
  random, so tests are unbiased estimates of U(p) by construction.
* The deployment utility D(p) is the mean *test-split* accuracy over seeds; it is
  never seen by the search and measures what a selected model actually delivers.
* Because every configuration is enumerated, the optimum and every local optimum
  (under a Hamming neighbourhood of radius r) are known exactly.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent.parent / "benchmarks"

NB201_OPS = ["none", "skip_connect", "nor_conv_1x1", "nor_conv_3x3", "avg_pool_3x3"]


@dataclass
class Landscape:
    name: str
    codes: np.ndarray          # n x G integer genes
    arity: np.ndarray          # G, number of values per gene
    val_runs: np.ndarray       # n x S validation accuracy per seed (in [0,1])
    test_runs: np.ndarray      # n x S test accuracy per seed (in [0,1])
    gene_names: list = field(default_factory=list)
    _nbr: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self.n, self.G = self.codes.shape
        self.S = self.val_runs.shape[1]
        self.n_seeds = np.isfinite(self.val_runs).sum(1)
        self.U = np.nanmean(self.val_runs, 1)
        self.D = np.nanmean(self.test_runs, 1)
        self.Ustar = float(self.U.max())
        self.argopt = int(self.U.argmax())
        self.radix = np.concatenate([[1], np.cumprod(self.arity[::-1])[:-1]])[::-1].astype(np.int64)
        idx = self.codes.astype(np.int64) @ self.radix
        assert np.all(idx == np.arange(self.n)), "codes must be in mixed-radix order"
        # compact per-config run lists for fast sampling (seeds may be missing)
        self._runs = [self.val_runs[i, np.isfinite(self.val_runs[i])] for i in range(self.n)]
        self._mu = self.U.copy()
        self._drawn = {}
        sd = np.array([r.std(ddof=1) if len(r) > 1 else np.nan for r in self._runs])
        self.seed_sd = sd
        # Configurations with a single stored run (some NAS-Bench-201 cells) would otherwise be
        # noise-free. Their tests add a residual drawn from configurations of similar utility
        # that have >= 2 runs (residuals rescaled by sqrt(k/(k-1)) to undo the shrinkage
        # towards the per-configuration mean).
        self._single = self.n_seeds < 2
        if self._single.any():
            nb = 20
            edges = np.quantile(self.U, np.linspace(0, 1, nb + 1)[1:-1])
            self._bin = np.searchsorted(edges, self.U)
            pools = [[] for _ in range(nb)]
            for i in np.where(~self._single)[0]:
                k = len(self._runs[i])
                pools[self._bin[i]].extend((self._runs[i] - self.U[i]) * np.sqrt(k / (k - 1)))
            allres = np.concatenate([np.asarray(q) for q in pools if len(q)])
            self._pools = [np.asarray(q) if len(q) > 20 else allres for q in pools]

    # ------------------------------------------------------------------ tests
    noise_mult: float = 1.0  # scales each run's deviation from the run mean, in logit space
    fresh: bool = True        # draw each configuration's stored runs without replacement first

    def reset(self):
        """Forget which stored runs have been drawn (call at the start of every search)."""
        self._drawn = {}
        self.n_tests = 0
        self.n_stale = 0

    def test(self, p: int, rng: np.random.Generator) -> float:
        r = self._runs[p]
        self.n_tests = getattr(self, "n_tests", 0) + 1
        if len(r) < 2:
            pool = self._pools[self._bin[p]]
            y = float(self._mu[p] + pool[rng.integers(len(pool))])
        elif self.fresh:
            # every re-test is a new seed until the stored seeds are used up
            d = self._drawn.setdefault(p, [rng.permutation(len(r)), 0])
            if d[1] < len(r):
                y = float(r[d[0][d[1]]])
                d[1] += 1
            else:
                y = float(r[rng.integers(len(r))])
                self.n_stale = getattr(self, "n_stale", 0) + 1
        else:
            y = float(r[rng.integers(len(r))])
        if self.noise_mult != 1.0:
            y = self._scale(p, y)
        return y

    def _scale(self, p, y):
        """Stretch a run's deviation from its configuration's run mean in logit space, then
        shift so that the configuration's mean over its runs is unchanged (mean-preserving)."""
        m = self.noise_mult
        lg = lambda x: np.log(np.clip(x, 1e-4, 1 - 1e-4) / (1 - np.clip(x, 1e-4, 1 - 1e-4)))
        sg = lambda z: 1 / (1 + np.exp(-z))
        c = lg(self._mu[p])
        key = (m, p)
        if not hasattr(self, "_shift"):
            self._shift = {}
        if key not in self._shift:
            r = self._runs[p] if len(self._runs[p]) >= 2 else self._mu[p] + self._pools[self._bin[p]]
            self._shift[key] = self._mu[p] - float(np.mean(sg(c + m * (lg(np.asarray(r)) - c))))
        return float(sg(c + m * (lg(y) - c)) + self._shift[key])

    # ------------------------------------------------------------ neighbours
    def neighbours(self, radius: int) -> np.ndarray:
        """All configurations within Hamming distance `radius` (excluding self), n x K."""
        if radius in self._nbr:
            return self._nbr[radius]
        cols = []
        for r in range(1, radius + 1):
            for genes in itertools.combinations(range(self.G), r):
                for shifts in itertools.product(*[range(1, self.arity[g]) for g in genes]):
                    new = self.codes.copy()
                    for g, s in zip(genes, shifts):
                        new[:, g] = (new[:, g] + s) % self.arity[g]
                    cols.append(new.astype(np.int64) @ self.radix)
        nb = np.stack(cols, 1)
        self._nbr[radius] = nb
        return nb

    def random_variant(self, p: int, radius: int, rng: np.random.Generator) -> int:
        """A uniformly random configuration at Hamming distance 1..radius from p."""
        r = int(rng.integers(1, radius + 1)) if radius > 1 else 1
        genes = rng.choice(self.G, size=r, replace=False)
        q = p
        code = self.codes[p]
        for g in genes:
            s = int(rng.integers(1, self.arity[g]))
            newv = (code[g] + s) % self.arity[g]
            q += (newv - code[g]) * self.radix[g]
        return int(q)

    def local_optima(self, radius: int) -> np.ndarray:
        nb = self.neighbours(radius)
        return self.U > self.U[nb].max(1)

    # --------------------------------------------------------------- summary
    def summary(self) -> dict:
        top = np.sort(self.U)[::-1]
        k = max(10, self.n // 20)
        return dict(
            name=self.name, n=self.n, genes=self.G, seeds=self.S,
            Ustar=self.Ustar, Umean=float(self.U.mean()), Usd=float(self.U.std()),
            Usd_top5=float(top[:k].std()), gap_1_2=float(top[0] - top[1]),
            gap_1_10=float(top[0] - top[9]),
            seed_sd_median=float(np.nanmedian(self.seed_sd)),
            seed_sd_top5=float(np.nanmedian(self.seed_sd[np.argsort(-self.U)[:k]])),
            n_local_r1=int(self.local_optima(1).sum()), n_local_r2=int(self.local_optima(2).sum()),
            D_of_argopt=float(self.D[self.argopt]), Dstar=float(np.nanmax(self.D)),
            rank_corr_val_test=float(_spearman(self.U, self.D)),
            frac_single_run=float((self.n_seeds < 2).mean()),
            # independent replication of the ranking from the runs searches draw from
            rank_of_opt_in_search_runs=int((self._mu > self._mu[self.argopt]).sum() + 1),
            U_of_search_argmax=float(self.U[int(np.argmax(self._mu))]),
            n_within_1sd_excl_opt=int((self.U >= self.Ustar - np.nanmedian(self.seed_sd[np.argsort(-self.U)[:k]])).sum() - 1),
        )


def _spearman(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    ra = np.argsort(np.argsort(a[m]))
    rb = np.argsort(np.argsort(b[m]))
    return np.corrcoef(ra, rb)[0, 1]


# ------------------------------------------------------------------ loaders
def load_mlp(dataset: str) -> Landscape:
    z = np.load(BENCH_DIR / f"mlp_{dataset}.npz", allow_pickle=False)
    codes = z["configs"].astype(np.int64)
    return Landscape(name=f"MLP-{dataset}", codes=codes, arity=np.full(codes.shape[1], 2),
                     val_runs=z["val"].astype(np.float64), test_runs=z["test"].astype(np.float64),
                     gene_names=list(z["features"]))


def nb201_codes(arch_strs) -> np.ndarray:
    codes = []
    for s in arch_strs:
        ops = [tok.split("~")[0] for tok in s.split("|") if "~" in tok]
        codes.append([NB201_OPS.index(o) for o in ops])
    return np.array(codes, np.int64)


def load_nb201(dataset: str) -> Landscape:
    """dataset in {'cifar10', 'cifar100', 'ImageNet16-120'}.

    For CIFAR-10 the searchable signal is the 'cifar10-valid' run (train on half of
    the training set, evaluate on the other half) and deployment is the test accuracy
    of the same runs; for CIFAR-100 and ImageNet16-120 the validation and test halves
    of the original test set are used, as in the NAS-Bench-201 protocol.
    """
    z = np.load(BENCH_DIR / "nb201.npz", allow_pickle=False)
    codes = nb201_codes(z["arch_str"])
    order = np.argsort(codes @ (5 ** np.arange(5, -1, -1)))
    codes = codes[order]
    if dataset == "cifar10":
        val, test = z["cifar10-valid__valid"], z["cifar10-valid__test"]
    else:
        val, test = z[f"{dataset}__valid"], z[f"{dataset}__xtest"]
    val = val[order].astype(np.float64) / 100.0
    test = test[order].astype(np.float64) / 100.0
    return Landscape(name=f"NB201-{dataset}", codes=codes, arity=np.full(6, 5),
                     val_runs=val, test_runs=test, gene_names=[f"edge{i}" for i in range(6)])


def load_all(fresh_truth: bool = True) -> list[Landscape]:
    """The six landscapes. With fresh_truth, MLP searches draw from independent extra seeds."""
    out = []
    for d in ("digits", "letter", "fashion"):
        if fresh_truth and (BENCH_DIR / f"mlp_{d}_extra.npz").exists():
            out.append(load_mlp_fresh(d))
        elif (BENCH_DIR / f"mlp_{d}.npz").exists():
            out.append(load_mlp(d))
    if (BENCH_DIR / "nb201.npz").exists():
        for d in ("cifar10", "cifar100", "ImageNet16-120"):
            out.append(load_nb201(d))
    return out


def load_mlp_holdout(dataset: str, n_search: int = 4) -> Landscape:
    """Seed-split variant of an MLP landscape for an independent ground truth.

    Tests (what a search sees) are drawn from the first `n_search` seeds of each
    configuration; the utility used to score the shipped model, the optimum and the local
    optima is the mean of the remaining seeds, which no search ever observes."""
    z = np.load(BENCH_DIR / f"mlp_{dataset}.npz", allow_pickle=False)
    codes = z["configs"].astype(np.int64)
    val = z["val"].astype(np.float64)
    L = Landscape(name=f"MLP-{dataset}-holdout", codes=codes, arity=np.full(codes.shape[1], 2),
                  val_runs=val[:, n_search:], test_runs=z["test"].astype(np.float64)[:, n_search:],
                  gene_names=list(z["features"]))
    L._runs = [val[i, :n_search] for i in range(L.n)]
    L._mu = np.array([r.mean() for r in L._runs])
    L._single = np.zeros(L.n, bool)
    return L


def load_mlp_fresh(dataset: str) -> Landscape:
    """MLP landscape with an independent ground truth and fresh seeds for every test.

    The utility U (optimum, local optima, regret) is the mean over the 8 original seeds,
    exactly as in `load_mlp`. Searches never see those runs: their tests are drawn, without
    replacement, from 16 further seeds trained independently (benchmarks/mlp_<d>_extra.npz),
    so a re-test is a genuinely new training run and the truth is out of sample."""
    L = load_mlp(dataset)
    z = np.load(BENCH_DIR / f"mlp_{dataset}_extra.npz", allow_pickle=False)
    extra = z["val"].astype(np.float64)
    L.name = f"MLP-{dataset}"
    L._runs = [extra[i] for i in range(L.n)]
    L._mu = extra.mean(1)
    L._single = np.zeros(L.n, bool)
    L.search_sd = extra.std(1, ddof=1)
    return L


def load_mlp_circular(dataset: str, k: int) -> Landscape:
    """Benchmark-style landscape: utility and tests both come from the first k stored seeds
    (as in tabular benchmarks with k runs per configuration). `U_alt` holds an independent
    truth, the mean of the 16 extra seeds, used to score the same searches out of sample."""
    z = np.load(BENCH_DIR / f"mlp_{dataset}.npz", allow_pickle=False)
    codes = z["configs"].astype(np.int64)
    L = Landscape(name=f"MLP-{dataset}-circ{k}", codes=codes, arity=np.full(codes.shape[1], 2),
                  val_runs=z["val"].astype(np.float64)[:, :k], test_runs=z["test"].astype(np.float64)[:, :k],
                  gene_names=list(z["features"]))
    L.U_alt = np.load(BENCH_DIR / f"mlp_{dataset}_extra.npz", allow_pickle=False)["val"].astype(np.float64).mean(1)
    return L


def load_mlp_crossfit(dataset: str, fold: int) -> Landscape:
    """MLP landscape whose truth is the fold-th block of 8 of the 24 seeds (0: the original 8);
    searches draw from the other 16 without replacement."""
    a = np.load(BENCH_DIR / f"mlp_{dataset}.npz", allow_pickle=False)
    b = np.load(BENCH_DIR / f"mlp_{dataset}_extra.npz", allow_pickle=False)
    val = np.concatenate([a["val"], b["val"]], 1).astype(np.float64)
    test = np.concatenate([a["test"], b["test"]], 1).astype(np.float64)
    tr = np.arange(8 * fold, 8 * fold + 8)
    se = np.setdiff1d(np.arange(24), tr)
    codes = a["configs"].astype(np.int64)
    L = Landscape(name=f"MLP-{dataset}-cf{fold}", codes=codes, arity=np.full(codes.shape[1], 2),
                  val_runs=val[:, tr], test_runs=test[:, tr], gene_names=list(a["features"]))
    L._runs = [val[i, se] for i in range(L.n)]
    L._mu = val[:, se].mean(1)
    L._single = np.zeros(L.n, bool)
    L.U_alt = L._mu.copy()  # benchmark-style utility: the mean of the runs the search draws from
    return L


HPOBENCH_NN = ["australian", "blood_transfusion", "car", "credit_g", "kc1", "phoneme", "segment", "vehicle"]


def load_hpobench_nn(dataset: str, fold: int) -> Landscape:
    """HPOBench tabular MLP benchmark (Eggensperger et al., 2021): 30,000 configurations x 5 seeds.

    Fold f holds out seeds {f, f+1 mod 5} as the truth; searches draw from the other three without
    replacement. `U_alt` is the mean of the three search runs, i.e. the utility a tabular benchmark
    would report if it stored only those runs (benchmark-style scoring of the same search)."""
    z = np.load(BENCH_DIR / f"hpobench_nn_{dataset}.npz", allow_pickle=False)
    val = z["val"].astype(np.float64)
    tr = np.array([fold % 5, (fold + 1) % 5])
    se = np.setdiff1d(np.arange(5), tr)
    L = Landscape(name=f"HPOB-{dataset}-f{fold}", codes=z["configs"].astype(np.int64), arity=z["arity"].astype(np.int64),
                  val_runs=val[:, tr], test_runs=val[:, tr], gene_names=list(z["features"]))
    L._runs = [val[i, se] for i in range(L.n)]
    L._mu = val[:, se].mean(1)
    L._single = np.zeros(L.n, bool)
    L.U_alt = L._mu.copy()
    L.lo_radius = 1
    return L
