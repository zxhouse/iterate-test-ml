"""Search policies over an enumerated landscape under a fixed evaluation budget.

Every policy spends exactly `budget` evaluations (training runs). After each
evaluation the policy's record book is updated; at the requested checkpoints the
configuration the policy would *ship* is recorded together with what the policy
believes about it.

Policies
--------
rs        random search, every configuration evaluated once (standard HPO practice)
rea       regularised evolution (Real et al., 2019), single evaluations
ls        local search with full one-gene neighbourhoods and random restarts
           (White et al., 2021), single evaluations
loop      the iterate-test loop of Kuras & Kleczynski (2026): each round builds
           `n_new` new variants of a leading configuration and spends the remaining
           tests of the round re-testing the leaders (and, optionally, one prototype
           in rotation); ideas are optionally pre-screened by a cheap surrogate
ucb       upper-confidence-bound re-testing among tested configurations, with a new
           variant of the favourite injected every `every` evaluations
rea_rt    regularised evolution in which a share of the budget re-tests the leaders
           (the loop's allocation principle transplanted into a standard optimiser)
"""
from __future__ import annotations

import numpy as np

from .landscape import Landscape

DEFAULT_SIGMA = 0.01


class Book:
    """Running record of evaluations: counts, sums and sums of squares."""

    def __init__(self, L: Landscape):
        self.L = L
        self.cnt = np.zeros(L.n, np.int64)
        self.s1 = np.zeros(L.n)
        self.s2 = np.zeros(L.n)
        self.tested: list[int] = []
        self.t = 0

    def observe(self, p: int, y: float):
        if self.cnt[p] == 0:
            self.tested.append(p)
        self.cnt[p] += 1
        self.s1[p] += y
        self.s2[p] += y * y
        self.t += 1

    def means(self, idx=None):
        idx = np.asarray(self.tested if idx is None else idx)
        return self.s1[idx] / self.cnt[idx]

    def sigma(self) -> float:
        """Pooled within-configuration standard deviation from re-tested configurations."""
        T = np.asarray(self.tested, dtype=np.int64)
        c = self.cnt[T]
        m = c >= 2
        if m.sum() == 0 or (c[m] - 1).sum() < 3:
            return DEFAULT_SIGMA
        ss = self.s2[T][m] - self.s1[T][m] ** 2 / c[m]
        return float(np.sqrt(max(ss.sum(), 0) / (c[m] - 1).sum())) or DEFAULT_SIGMA

    def posterior(self):
        """Empirical-Bayes normal-normal posterior (mean, sd) for every tested configuration."""
        T = np.asarray(self.tested, dtype=np.int64)
        c = self.cnt[T]
        xbar = self.s1[T] / c
        s2 = self.sigma() ** 2
        m0 = xbar.mean()
        v0 = max(xbar.var() - s2 * np.mean(1.0 / c), 1e-8) if len(T) > 2 else 1.0
        prec = 1.0 / v0 + c / s2
        mu = (m0 / v0 + xbar * c / s2) / prec
        return T, xbar, mu, np.sqrt(1.0 / prec)

    def ship(self, rule: str = "mean") -> tuple[int, float]:
        """Configuration shipped under `rule` and the naive belief (sample mean) about it."""
        if rule == "mean" and getattr(self, "ship_fn", None) is not None:
            p = int(self.ship_fn())
            return p, float(self.s1[p] / self.cnt[p])
        T, xbar, mu, sd = self.posterior()
        if rule == "mean":
            k = int(np.argmax(xbar))
        elif rule == "eb":
            k = int(np.argmax(mu))
        elif rule == "lcb":
            k = int(np.argmax(mu - sd))
        else:
            raise ValueError(rule)
        return int(T[k]), float(xbar[k])

    def leaders(self, k: int) -> np.ndarray:
        T = np.asarray(self.tested, dtype=np.int64)
        xb = self.s1[T] / self.cnt[T]
        k = min(k, len(T))
        return T[np.argsort(-xb)[:k]]


class Recorder:
    RULES = ("mean", "eb", "lcb")

    def __init__(self, L: Landscape, checkpoints, radius_lo: int = 2):
        self.L = L
        self.cps = sorted(checkpoints)
        self.lo = L.local_optima(getattr(L, "lo_radius", radius_lo))
        self.rows = []

    def maybe(self, book: Book, force=False):
        if book.t in self.cps:
            L = self.L
            T = np.asarray(book.tested)
            row = dict(t=book.t, found=float(L.U[T].max()), n_tested=len(T),
                       found_is_lo=bool(self.lo[T[np.argmax(L.U[T])]]),
                       stale_share=getattr(L, "n_stale", 0) / max(getattr(L, "n_tests", 0), 1))
            Ualt = getattr(L, "U_alt", None)
            if Ualt is not None:
                row["Ualt_star"] = float(Ualt.max())
            for rule in self.RULES:
                p, belief = book.ship(rule)
                if Ualt is not None:
                    row[f"Ualt_{rule}"] = float(Ualt[p])
                row[f"U_{rule}"] = float(L.U[p])
                row[f"D_{rule}"] = float(L.D[p])
                row[f"belief_{rule}"] = belief
                row[f"lo_{rule}"] = bool(self.lo[p])
                row[f"n_{rule}"] = int(book.cnt[p])
            self.rows.append(row)


# ----------------------------------------------------------------- surrogate
class AdditiveSurrogate:
    """Ridge regression of sample means on one-hot genes (an additive model of gene effects)."""

    def __init__(self, L: Landscape, lam: float = 1.0):
        self.L = L
        offs = np.concatenate([[0], np.cumsum(L.arity)[:-1]])
        self.cols = L.codes + offs  # n x G column indices
        self.d = int(L.arity.sum())
        self.lam = lam
        self.w = None

    def fit(self, book: Book):
        T = np.asarray(book.tested)
        if len(T) < 3:
            self.w = None
            return
        y = book.s1[T] / book.cnt[T]
        wts = np.sqrt(book.cnt[T].astype(float))
        X = np.zeros((len(T), self.d))
        np.put_along_axis(X, self.cols[T], 1.0, axis=1)
        mu = y.mean()
        Xw, yw = X * wts[:, None], (y - mu) * wts
        A = Xw.T @ Xw + self.lam * np.eye(self.d)
        self.w = np.linalg.solve(A, Xw.T @ yw)
        self.mu = mu

    def predict(self, idx):
        idx = np.asarray(idx)
        if self.w is None:
            return np.zeros(len(idx))
        return self.mu + self.w[self.cols[idx]].sum(1)


# ------------------------------------------------------------------ policies
def _new_random(L, book, rng):
    for _ in range(1000):
        p = int(rng.integers(L.n))
        if book.cnt[p] == 0:
            return p
    return int(rng.integers(L.n))


def run_rs(L, budget, rng, rec, bias=0.0):
    book = Book(L)
    while book.t < budget:
        p = _new_random(L, book, rng)
        book.observe(p, L.test(p, rng))
        rec.maybe(book)
    return book


def run_rea(L, budget, rng, rec, pop=20, sample=5, radius=1, retest_share=0.0, bias=0.0):
    """Regularised evolution; with retest_share>0 a share of evaluations re-tests the leaders
    and tournament fitness is the running sample mean (the rea_rt variant)."""
    book = Book(L)
    from collections import deque
    population = deque()
    acc = 0.0
    while book.t < budget:
        if len(population) < pop:
            p = _new_random(L, book, rng)
            book.observe(p, L.test(p, rng))
            population.append(p)
            rec.maybe(book)
            continue
        acc += retest_share
        if acc >= 1.0 and book.t < budget:
            acc -= 1.0
            lead = book.leaders(3)
            q = int(lead[rng.integers(len(lead))])
            book.observe(q, L.test(q, rng))
            rec.maybe(book)
            continue
        cand = [population[i] for i in rng.choice(len(population), size=sample, replace=False)]
        fit = [book.s1[c] / book.cnt[c] for c in cand]
        parent = cand[int(np.argmax(fit))]
        child = L.random_variant(parent, radius, rng)
        book.observe(child, L.test(child, rng))
        population.append(child)
        population.popleft()
        rec.maybe(book)
    return book


def run_ls(L, budget, rng, rec, bias=0.0):
    """Local search (White et al., 2021): evaluate the one-gene neighbourhood of the current
    configuration in random order, move to the best neighbour if it improves, else restart."""
    book = Book(L)
    nb1 = L.neighbours(1)
    cur = _new_random(L, book, rng)
    book.observe(cur, L.test(cur, rng))
    rec.maybe(book)
    while book.t < budget:
        nbrs = nb1[cur][rng.permutation(nb1.shape[1])]
        improved = False
        best, bestv = cur, book.s1[cur] / book.cnt[cur]
        for q in nbrs:
            if book.t >= budget:
                break
            if book.cnt[q] == 0:
                book.observe(int(q), L.test(int(q), rng))
                rec.maybe(book)
            v = book.s1[q] / book.cnt[q]
            if v > bestv:
                best, bestv, improved = int(q), v, True
        if improved:
            cur = best
        elif book.t < budget:
            cur = _new_random(L, book, rng)
            book.observe(cur, L.test(cur, rng))
            rec.maybe(book)
    return book


def run_loop(L, budget, rng, rec, n_new=1.0, tests_per_round=5, n_leaders=3, ideas=5,
             radius=2, screen=True, rotate=True, bias=0.0, retention=None, n_start=5):
    """The iterate-test loop. n_new may be fractional (e.g. 0.5 = one new prototype every
    other round). With n_new=1 and rotate=True the round is: 1 new, 3 leader re-tests,
    1 rotating re-test (the baseline of the base paper). `bias` inflates every re-test of
    the current favourite (confirmation bias)."""
    book = Book(L)
    sur = AdditiveSurrogate(L) if screen else None
    pool: dict[int, float] = {}
    rot = 0
    acc_new = 0.0

    def test(p):
        y = L.test(p, rng)
        if bias:
            fav = book.leaders(1)
            if len(fav) and fav[0] == p:
                y += bias
        book.observe(p, y)
        rec.maybe(book)

    for _ in range(min(n_start, budget)):
        test(_new_random(L, book, rng))
    while book.t < budget:
        # ideation: variants of a random leader
        lead = book.leaders(n_leaders)
        parent = int(lead[rng.integers(len(lead))])
        round_ideas = []
        for _ in range(ideas):
            q = L.random_variant(parent, radius, rng)
            if book.cnt[q] == 0:
                round_ideas.append(q)
                pool[q] = 1.0
        acc_new += n_new
        n_build = int(acc_new)
        acc_new -= n_build
        slots = tests_per_round
        if sur is not None:
            sur.fit(book)
        for _ in range(n_build):
            if book.t >= budget or slots == 0:
                break
            cands = [q for q in (pool if screen else round_ideas) if book.cnt[q] == 0]
            if not cands:
                cands = [_new_random(L, book, rng)]
            if screen:
                pred = sur.predict(cands)
                q = int(cands[int(np.argmax(pred))])
            else:
                q = int(cands[rng.integers(len(cands))])
            pool.pop(q, None)
            test(q)
            slots -= 1
        # re-tests
        lead = book.leaders(n_leaders)
        rt = []
        if rotate and n_new <= 1 and slots >= 2:
            rt_rot = 1
        else:
            rt_rot = 0
        n_lead_tests = slots - rt_rot
        for j in range(n_lead_tests):
            rt.append(int(lead[j % len(lead)]))
        if rt_rot:
            T = book.tested
            rt.append(int(T[rot % len(T)]))
            rot += 1
        for q in rt:
            if book.t >= budget:
                break
            test(q)
    return book


def run_ucb(L, budget, rng, rec, c=1.0, every=5, radius=2, screen=True, ideas=5, n_start=5, bias=0.0):
    book = Book(L)
    sur = AdditiveSurrogate(L) if screen else None
    for _ in range(min(n_start, budget)):
        p = _new_random(L, book, rng)
        book.observe(p, L.test(p, rng))
        rec.maybe(book)
    while book.t < budget:
        if book.t % every == 0:
            fav = book.leaders(1)[0]
            cands = [q for q in (L.random_variant(int(fav), radius, rng) for _ in range(ideas))
                     if book.cnt[q] == 0] or [_new_random(L, book, rng)]
            if screen:
                sur.fit(book)
                q = int(cands[int(np.argmax(sur.predict(cands)))])
            else:
                q = int(cands[0])
        else:
            T = np.asarray(book.tested)
            sig = book.sigma()
            score = book.s1[T] / book.cnt[T] + c * sig * np.sqrt(np.log(book.t + 1) / book.cnt[T])
            q = int(T[np.argmax(score)])
        book.observe(q, L.test(q, rng))
        rec.maybe(book)
    return book


POLICIES = {
    "rs": run_rs,
    "rea": run_rea,
    "ls": run_ls,
    "loop": run_loop,
    "ucb": run_ucb,
}


def simulate(L, policy, budget, seed, checkpoints=None, **kw):
    rng = np.random.default_rng(seed)
    L.reset()
    cps = checkpoints or [budget]
    rec = Recorder(L, [c for c in cps if c <= budget])
    if policy == "rea_rt":
        run_rea(L, budget, rng, rec, retest_share=kw.pop("retest_share", 0.6), **kw)
    elif policy == "loop_noscreen":
        run_loop(L, budget, rng, rec, screen=False, **kw)
    elif policy in ("rea_top5", "rs_top5", "tpe_top5"):
        run_topk(L, budget, rng, rec, base=policy.split("_")[0], **kw)
    elif policy == "rea_adapt_n2":
        run_rea_adapt(L, budget, rng, rec, min_n=2, **kw)
    elif policy == "rea_adapt_z2":
        run_rea_adapt(L, budget, rng, rec, z=2.0, **kw)
    elif policy == "rs_adapt":
        run_rea_adapt(L, budget, rng, rec, pop=10**9, **kw)
    elif policy == "tpe_adapt":
        run_tpe(L, budget, rng, rec, gate_z=1.0, **kw)
    elif policy == "ucb_noscreen":
        run_ucb(L, budget, rng, rec, screen=False, **kw)
    else:
        POLICIES[policy](L, budget, rng, rec, **kw)
    return rec.rows


def run_tpe(L, budget, rng, rec, n_startup=20, bias=0.0, gate_z=None):
    """Tree-structured Parzen estimator (Optuna), one evaluation per suggested configuration.
    A configuration suggested again is evaluated again, as in ordinary use."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    sampler = optuna.samplers.TPESampler(seed=int(rng.integers(2**31)), n_startup_trials=n_startup,
                                         multivariate=True)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    book = Book(L)
    gate = EvidenceGate(gate_z) if gate_z is not None else None
    while book.t < budget:
        q = gate(book) if gate is not None else None
        if q is not None:
            study.enqueue_trial({f"g{g}": int(L.codes[q, g]) for g in range(L.G)})
        tr = study.ask()
        code = [tr.suggest_categorical(f"g{g}", list(range(int(L.arity[g])))) for g in range(L.G)]
        p = int(np.asarray(code, np.int64) @ L.radix)
        y = L.test(p, rng)
        study.tell(tr, y)
        book.observe(p, y)
        rec.maybe(book)
    return book


POLICIES["tpe"] = run_tpe


class EvidenceGate:
    """Decides, before each training run, whether the run should re-train a leader.

    The two configurations with the highest sample means, a and b, are compared. If their
    difference is smaller than z standard errors (sigma pooled from re-trained configurations),
    the one of the pair with fewer runs is re-trained. Re-tests are capped at `max_share` of
    the runs spent so far so that new configurations keep arriving."""

    def __init__(self, z=1.0, max_share=0.8, min_n=1):
        self.z, self.max_share, self.n_rt, self.min_n = z, max_share, 0, min_n

    def __call__(self, book):
        if len(book.tested) < 2 or self.n_rt >= self.max_share * book.t:
            return None
        a, b = (int(x) for x in book.leaders(2))
        if book.cnt[a] < self.min_n:  # never ship a leader resting on fewer than min_n runs
            self.n_rt += 1
            return a
        ma, mb = book.s1[a] / book.cnt[a], book.s1[b] / book.cnt[b]
        se = book.sigma() * np.sqrt(1 / book.cnt[a] + 1 / book.cnt[b])
        if ma - mb < self.z * se:
            self.n_rt += 1
            return a if book.cnt[a] <= book.cnt[b] else b
        return None


def run_rea_adapt(L, budget, rng, rec, pop=20, sample=5, radius=1, z=1.0, max_share=0.8, bias=0.0, min_n=1):
    """Regularised evolution (or random search, pop=inf) with the evidence gate."""
    from collections import deque
    book = Book(L)
    gate = EvidenceGate(z, max_share, min_n)
    population = deque()
    while book.t < budget:
        q = gate(book)
        if q is not None:
            y = L.test(q, rng)
            if bias and q == int(book.leaders(1)[0]):
                y += bias
            book.observe(q, y)
            rec.maybe(book)
            continue
        if len(population) < pop:
            p = _new_random(L, book, rng)
            book.observe(p, L.test(p, rng))
            population.append(p)
            rec.maybe(book)
            continue
        cand = [population[i] for i in rng.choice(len(population), size=sample, replace=False)]
        fit = [book.s1[c] / book.cnt[c] for c in cand]
        parent = cand[int(np.argmax(fit))]
        child = L.random_variant(parent, radius, rng)
        book.observe(child, L.test(child, rng))
        population.append(child)
        population.popleft()
        rec.maybe(book)
    return book


POLICIES["rea_adapt"] = run_rea_adapt


class _NullRec:
    def maybe(self, book, force=False):
        pass


def run_topk(L, budget, rng, rec, base="rea", frac=0.2, k=5, bias=0.0):
    """Common practice: search with single evaluations, then re-train the top-k
    configurations (round robin) with the last `frac` of the budget and ship the best mean."""
    b1 = int(round((1 - frac) * budget))
    book = POLICIES[base](L, b1, rng, _NullRec())
    top = [int(q) for q in book.leaders(k)]
    i = 0
    while book.t < budget:
        q = top[i % len(top)]
        book.observe(q, L.test(q, rng))
        i += 1
        rec.maybe(book)
    return book


def run_smac(L, budget, rng, rec, bias=0.0, max_config_calls=3):
    """SMAC3 (HyperparameterOptimizationFacade: random forest, EI, intensification over seeds).
    Each SMAC trial is one training run (a fresh seed); the shipped model is SMAC's incumbent."""
    import logging
    import tempfile
    from ConfigSpace import Categorical, ConfigurationSpace
    from smac import HyperparameterOptimizationFacade as HPO, Scenario
    from smac.runhistory.dataclasses import TrialValue
    logging.getLogger("smac").setLevel(logging.ERROR)
    cs = ConfigurationSpace(seed=int(rng.integers(2**31)))
    cs.add([Categorical(f"g{g}", list(range(int(L.arity[g]))), ordered=True) for g in range(L.G)])
    out = tempfile.mkdtemp(prefix="smac_")
    sc = Scenario(cs, deterministic=False, n_trials=budget, seed=int(rng.integers(2**31)), output_directory=out)
    intens = HPO.get_intensifier(sc, max_config_calls=max_config_calls)
    smac = HPO(sc, lambda config, seed=0: 0.0, intensifier=intens, overwrite=True, logging_level=40)
    book = Book(L)
    code_of = lambda c: int(np.asarray([int(c[f"g{g}"]) for g in range(L.G)], np.int64) @ L.radix)

    def incumbent():
        inc = smac.intensifier.get_incumbent()
        return code_of(inc) if inc is not None else int(book.leaders(1)[0])

    book.ship_fn = incumbent
    while book.t < budget:
        ti = smac.ask()
        p = code_of(ti.config)
        y = L.test(p, rng)
        book.observe(p, y)
        smac.tell(ti, TrialValue(cost=-y))
        rec.maybe(book)
    import shutil
    shutil.rmtree(out, ignore_errors=True)
    return book


def run_gpbo(L, budget, rng, rec, n_init=10, n_cand=2000, refit_every=10, bias=0.0):
    """GP-based Bayesian optimization with a noise model (Matern-5/2 + white noise on ordinal
    encodings scaled to [0,1]), expected improvement over the posterior-mean incumbent, and
    recommendation by the highest posterior mean among evaluated configurations."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    from scipy.stats import norm
    X_all = L.codes / np.maximum(L.arity - 1, 1)
    book = Book(L)
    kern = ConstantKernel(1.0) * Matern(length_scale=np.full(L.G, 0.5), nu=2.5) + WhiteKernel(0.1)
    gp = None
    hist_p, hist_y = [], []

    def post_mean_best():
        if gp is None:
            return int(book.leaders(1)[0])
        T = np.asarray(book.tested, dtype=np.int64)
        return int(T[np.argmax(gp.predict(X_all[T]))])

    book.ship_fn = post_mean_best
    while book.t < budget:
        if book.t < n_init:
            p = _new_random(L, book, rng)
        else:
            if gp is None or book.t % refit_every == 0:
                ym, ys = np.mean(hist_y), np.std(hist_y) + 1e-9
                gp = GaussianProcessRegressor(kern if gp is None else gp.kernel_, normalize_y=False,
                                              optimizer="fmin_l_bfgs_b" if book.t % refit_every == 0 else None,
                                              n_restarts_optimizer=0, random_state=0)
                gp.fit(X_all[hist_p], (np.asarray(hist_y) - ym) / ys)
                gp._ym, gp._ys = ym, ys
            else:
                gp.fit(X_all[hist_p], (np.asarray(hist_y) - gp._ym) / gp._ys)
            T = np.asarray(book.tested, dtype=np.int64)
            lead = T[np.argsort(-gp.predict(X_all[T]))[:5]]
            cand = np.unique(np.concatenate([rng.integers(0, L.n, n_cand), L.neighbours(1)[lead].ravel()]))
            mu, sd = gp.predict(X_all[cand], return_std=True)
            best = gp.predict(X_all[T]).max()
            z = (mu - best) / np.maximum(sd, 1e-9)
            ei = (mu - best) * norm.cdf(z) + sd * norm.pdf(z)
            p = int(cand[np.argmax(ei)])
        y = L.test(p, rng)
        book.observe(p, y)
        hist_p.append(p)
        hist_y.append(y)
        rec.maybe(book)
    return book


POLICIES["smac"] = run_smac
POLICIES["gpbo"] = run_gpbo
