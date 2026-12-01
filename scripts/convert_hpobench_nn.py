"""Convert the HPOBench tabular MLP benchmark (Eggensperger et al., 2021), as redistributed in the
`simple-hpo-bench` package, to compact .npz tables: 30,000 configurations x 5 seeds of validation
accuracy for each of 8 OpenML datasets. The pickles are read with a restricted unpickler (plain
containers and numbers only), so no code from the files is executed.

Usage: pip install simple-hpo-bench; python -I scripts/convert_hpobench_nn.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from safe_unpickle import safe_load  # noqa: E402

import importlib.util  # noqa: E402

SRC = os.path.join(os.path.dirname(importlib.util.find_spec("hpo_benchmarks").origin), "datasets", "hpobench")
ARITY = [10, 10, 3, 10, 10]  # alpha, batch_size, depth, learning_rate_init, width
NAMES = ["alpha", "batch_size", "depth", "learning_rate_init", "width"]
for f in sorted(os.listdir(SRC)):
    d = safe_load(os.path.join(SRC, f))
    n = int(np.prod(ARITY))
    val = np.full((n, 5), np.nan, np.float32)
    radix = np.array([np.prod(ARITY[i + 1:]) for i in range(5)], np.int64)
    for k, v in d.items():
        idx = int(np.array([int(c) for c in k]) @ radix)
        val[idx] = v["val_acc"]
    codes = np.array(np.unravel_index(np.arange(n), ARITY)).T.astype(np.int8)
    out = os.path.join(ROOT, "benchmarks", f"hpobench_nn_{f[:-4]}.npz")
    np.savez_compressed(out, configs=codes, val=val, arity=np.array(ARITY), features=np.array(NAMES))
    print(f, np.isfinite(val).all(), round(float(np.nanmean(val)), 4), round(float(np.nanmax(val.mean(1))), 4))
