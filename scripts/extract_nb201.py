"""Extract final per-seed accuracies from the NAS-Bench-201 v1.0 pickle without unpickling it.

The full benchmark file is ~1.9 GB and expands to well over the memory of a
small machine when unpickled; unpickling a downloaded file would also execute
whatever the file asks for. This script instead walks the pickle opcode stream
(pickletools.genops), never constructs objects and never imports anything named
in the file. It tracks only strings, small integers and floats, which is enough to
recover, for every architecture and every (dataset, seed) training run of the
200-epoch ("full") schedule, the final accuracies on the validation and test splits.

Output: benchmarks/nb201.npz with arrays
  arch_str[15625], and for each dataset d in {cifar10-valid, cifar10, cifar100, ImageNet16-120}:
  <d>__valid[15625, n_seeds], <d>__test[15625, n_seeds] (NaN where a seed is missing).
"""
import pickletools
import sys
import time
from collections import defaultdict

import numpy as np

DATASETS = ["cifar10-valid", "cifar10", "cifar100", "ImageNet16-120"]
WANTED = {"x-valid@199": "valid", "ori-test@199": "test", "x-test@199": "xtest"}
STR_OPS = {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE"}
INT_OPS = {"BININT", "BININT1", "BININT2", "LONG1", "INT"}
GET_OPS = {"BINGET", "LONG_BINGET", "GET"}


def _keep(s):
    # only strings the state machine reacts to are remembered
    return (s in WANTED or s in DATASETS or s in ("arch_str", "less", "full")
            or s.startswith(("|", "eval_", "train_")))


def main(path, out, max_ops=None):
    memo = {}
    n_memo = 0
    last = None  # last pushed scalar (str/int/float) or None
    arch_strs = {}
    arch_index = {}
    cur_arch = None
    mode = None  # 'less' or 'full'
    cur_ds, cur_seed = None, None
    pending_key = None
    section = None
    prev = None  # previous scalar, for (dataset, seed) tuple detection
    results = defaultdict(dict)  # (arch, ds, seed) -> {split: acc}
    expect_arch_str = False
    t0 = time.time()
    with open(path, "rb") as f:
        for i, (op, arg, pos) in enumerate(pickletools.genops(f)):
            if max_ops and i >= max_ops:
                break
            name = op.name
            val = None
            if name in STR_OPS:
                val = arg
            elif name in GET_OPS:
                val = memo.get(arg)
            elif name in INT_OPS:
                val = int(arg)
            elif name == "BINFLOAT":
                val = float(arg)
            elif name == "MEMOIZE":
                if isinstance(last, str) and _keep(last):
                    memo[n_memo] = last
                n_memo += 1
                continue
            elif name in ("PUT", "BINPUT", "LONG_BINPUT"):
                if isinstance(last, str) and _keep(last):
                    memo[arg] = last
                continue
            elif name == "FRAME":
                continue
            last = val
            if val is None:
                continue
            # state machine on the scalar stream
            if isinstance(val, str):
                if expect_arch_str and val.startswith("|"):
                    if val not in arch_index:
                        arch_index[val] = len(arch_index)
                        arch_strs[arch_index[val]] = val
                    cur_arch = arch_index[val]
                    expect_arch_str = False
                if val == "arch_str":
                    expect_arch_str = True
                elif val in ("less", "full"):
                    mode = val
                elif val in DATASETS:
                    cur_ds = val
                if val.startswith(("eval_", "train_")):
                    section = val
                pending_key = WANTED.get(val) if section == "eval_acc1es" else None
            elif isinstance(val, int):
                if prev in DATASETS and val in (777, 888, 999, 111):
                    cur_ds, cur_seed = prev, val
                pending_key = None
            elif isinstance(val, float):
                if pending_key is not None and mode == "full" and cur_arch is not None and cur_seed is not None:
                    results[(cur_arch, cur_ds, cur_seed)][pending_key] = val
                pending_key = None
            prev = val
            if i % 20_000_000 == 0:
                print(f"ops={i/1e6:.0f}M pos={pos/1e9:.2f}GB archs={len(arch_strs)} recs={len(results)} "
                      f"t={time.time()-t0:.0f}s", flush=True)
    n = len(arch_strs)
    seeds = sorted({k[2] for k in results})
    print("archs", n, "seeds", seeds, "records", len(results))
    outd = {"arch_str": np.array([arch_strs[i] for i in range(n)]), "seeds": np.array(seeds)}
    for ds in DATASETS:
        for split in ("valid", "test", "xtest"):
            A = np.full((n, len(seeds)), np.nan, np.float32)
            for (a, d, s), r in results.items():
                if d == ds and split in r:
                    A[a, seeds.index(s)] = r[split]
            if np.isfinite(A).any():
                outd[f"{ds}__{split}"] = A
                print(ds, split, "finite", np.isfinite(A).sum(), "mean", np.nanmean(A))
    np.savez_compressed(out, **outd)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
