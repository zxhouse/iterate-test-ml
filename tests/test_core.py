import numpy as np

from dtml.landscape import Landscape
from dtml.policies import simulate, Book


def toy(G=8, S=6, seed=0):
    rng = np.random.default_rng(seed)
    import itertools
    codes = np.array(list(itertools.product([0, 1], repeat=G)))
    w = rng.normal(0, 0.02, G)
    inter = rng.normal(0, 0.01, (G, G))
    U = 0.8 + codes @ w + np.einsum("ni,ij,nj->n", codes, np.triu(inter, 1), codes)
    val = U[:, None] + rng.normal(0, 0.01, (len(U), S))
    return Landscape("toy", codes, np.full(G, 2), val, val + rng.normal(0, 0.003, val.shape))


def test_unbiased_tests():
    L = toy()
    rng = np.random.default_rng(1)
    p = 17
    ys = [L.test(p, rng) for _ in range(20000)]
    assert abs(np.mean(ys) - L.U[p]) < 1e-3


def test_neighbours_and_variants():
    L = toy()
    nb = L.neighbours(2)
    assert nb.shape == (256, 8 + 28)
    rng = np.random.default_rng(0)
    for _ in range(200):
        q = L.random_variant(5, 2, rng)
        d = (L.codes[q] != L.codes[5]).sum()
        assert 1 <= d <= 2


def test_policies_spend_budget():
    L = toy()
    for pol in ["rs", "rea", "ls", "loop", "ucb", "rea_rt", "loop_noscreen"]:
        rows = simulate(L, pol, 120, seed=3, checkpoints=[40, 120])
        assert [r["t"] for r in rows] == [40, 120], pol
        assert 0 <= rows[-1]["U_mean"] <= rows[-1]["found"] + 1e-12


def test_book_posterior_shrinks():
    L = toy()
    b = Book(L)
    rng = np.random.default_rng(0)
    for p in range(30):
        for _ in range(1 + p % 3):
            b.observe(p, L.test(p, rng))
    T, xbar, mu, sd = b.posterior()
    assert np.all(np.abs(mu - xbar.mean()) <= np.abs(xbar - xbar.mean()) + 1e-12)
