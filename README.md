# iterate-test-ml

Testbed and results for

> P. Kuraś, D. Kleczyński, K. Warpechowski — *Seed noise makes neural model search a selection problem and tabular benchmarks overconfident*.

It builds on the convergence theorem for the iterate–test loop of design thinking:

> P. Kuraś, A. Michalski, A. Gerka, P. Organiściak — *When does design thinking work? A convergence theorem for the iterate–test core*. Preprint, [arXiv:2611.03034](http://arxiv.org/abs/2611.03034) (2026).

## What is here

| Path | Contents |
|---|---|
| `dtml/landscape.py` | Exhaustively enumerated landscapes: utilities, seed-level tests (fresh seeds, without replacement), independent ground truth, local optima, bounded noise scaling |
| `dtml/policies.py` | Random search, regularized evolution (REA), local search, TPE (Optuna), the iterate–test loop, UCB re-testing, top-k re-training, LCB shipping and the **evidence gate** (`EvidenceGate`) that wraps any proposal mechanism |
| `scripts/build_mlp_bench.py` | Trains all 1,024 MLP configurations × seeds on Digits, Letter or Fashion-MNIST (CPU, PyTorch) |
| `scripts/extract_nb201.py` | Reads per-seed final accuracies from the NAS-Bench-201 v1.0 pickle **without unpickling it** (opcode stream only) |
| `scripts/run_experiments.py` | All experiments: `landscapes`, `policies`, `allocation`, `noise`, `bias`, `horizon`, `horizon_single`, `circular` (benchmark-style vs held-out scoring), `hpob`, `crossfit`, `mlp_bo`, `practical` (dense budgets for top-5 re-training) |
| `scripts/rho_pilot.py` | Pilot estimation of the noise-to-gap ratio before a search, and the identification floor as a function of the number of search runs per configuration |
| `scripts/practical_analysis.py` | Practical gains: training runs saved at equal regret, chance of shipping a top-10 network, test accuracy, share of overstated accuracy reports |
| `scripts/floor_resplit.py`, `scripts/pilot_gate.py` | Identification floor over random seed partitions; reconstruction of the gate pilot |
| `scripts/make_figures.py` | All figures (`figures/`), summary tables and numbers (`results/`) from the raw results |
| `scripts/convert_hpobench_nn.py` | Converts the HPOBench tabular MLP benchmark (Eggensperger et al., 2021; via `simple-hpo-bench`) to `benchmarks/hpobench_nn_*.npz` with a restricted unpickler |
| `benchmarks/` | The landscapes: `mlp_{digits,letter,fashion}.npz` (8 ground-truth seeds), `mlp_*_extra.npz` (16 search seeds), `nb201.npz` (compact NAS-Bench-201 table) |
| `results/` | Raw outputs of the final experiments; `results/round1/` holds the first-round results under the earlier, circular protocol, and `results/round2_superseded/` the allocation/noise runs before the mean-preserving noise fix (kept for transparency) |

## Reproduce

```bash
pip install -r requirements.txt
python -m pytest -q tests
# landscapes (optional; the .npz files are included)
python scripts/build_mlp_bench.py --dataset digits --seeds 8 --out benchmarks/mlp_digits.npz
python scripts/build_mlp_bench.py --dataset digits --seeds 16 --seed-base 900000 --out benchmarks/mlp_digits_extra.npz
# experiments (2 processes; about four hours on two CPU cores in total)
for e in landscapes policies allocation noise bias horizon horizon_single circular hpob crossfit mlp_bo practical; do python scripts/run_experiments.py $e; done
python scripts/make_figures.py && python scripts/practical_analysis.py && python scripts/rho_pilot.py
```

NAS-Bench-201: download `nasbench201_v1_0-e61699.pkl` (from the NAS-Bench-201 authors, or the Hugging Face mirror `ThunderStruct/NASBench`) and run `python -I scripts/extract_nb201.py <pkl> benchmarks/nb201.npz`.

## Using the evidence gate in your own search

```python
from dtml.policies import Book, EvidenceGate
book, gate = Book(landscape), EvidenceGate(z=1.0, max_share=0.8)
while book.t < budget:
    q = gate(book)                 # a leader to re-train, or None
    if q is None:
        q = my_optimizer.propose()  # any proposal mechanism
    book.observe(q, train_and_validate(q, seed=fresh_seed()))
ship = book.ship("mean")
```

## Licence and citation

MIT (see `LICENSE`). The files `benchmarks/hpobench_nn_*.npz` are derived from HPOBench (Eggensperger et al., 2021; Apache-2.0) and `benchmarks/nb201.npz` from NAS-Bench-201 (Dong & Yang, 2020); cite the original benchmarks when using them. Please cite the testbed and the base preprint (see `CITATION.cff`).
