"""Reconstruction of the pilot that fixed the gate's threshold (z = 1) before the reported experiments.

The pilot was run interactively during development on the Digits MLP landscape (8 stored seeds,
the round-1 protocol in which tests re-sample the runs that define the utility), with seeds 0-39,
a budget of 300 runs, comparing REA, REA with a fixed re-test share and the gate with z = 1 and
z = 2. At the time the gate only became active once REA's population was full; with that earlier
implementation z = 1 gave the lower regret (about 0.21 vs 0.29 pp). This script re-runs the same
comparison with the final gate code (active from the first runs). With the final code, z = 2 gives
the lower regret on the pilot (see results/pilot_gate.csv); the paper keeps the pre-specified z = 1
and reports z = 2 as a sensitivity analysis. No reported experiment uses seeds 0-39.
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dtml.landscape import load_mlp  # noqa: E402
from dtml.policies import simulate  # noqa: E402

L = load_mlp("digits")
L.fresh = False  # round-1 sampling (with replacement), as in the pilot
rows = []
for pol, kw in [("rea", {}), ("rea_rt", {}), ("rea_adapt", {}), ("rea_adapt", {"z": 2.0})]:
    for s in range(40):
        r = simulate(L, pol, 300, s, [300], **kw)[-1]
        rows.append(dict(policy=pol, z=kw.get("z", 1.0 if pol == "rea_adapt" else np.nan), seed=s,
                         regret_pp=100 * (L.Ustar - r["U_mean"]), over_pp=100 * (r["belief_mean"] - r["U_mean"])))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(ROOT, "results", "pilot_gate.csv"), index=False)
print(df.groupby(["policy", "z"], dropna=False)[["regret_pp", "over_pp"]].mean().round(3))
