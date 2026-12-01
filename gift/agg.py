"""Leaderboard-style aggregates from per-config results of run_gift_cfg.py, against the published rows.

    python agg.py <outputs/NAME> [published model dir name, default Timestral-28M]

Per config: MASE and CRPS (mean weighted sum quantile loss) as in the GIFT-Eval notebooks. Aggregate: the geometric mean over
configs of (metric / Seasonal Naive's), which is the leaderboard's MASE and CRPS. Prints it for the model and for the published
reference over the SAME configs, then the per-config ratio model / reference.
"""
import glob
import json
import math
import os
import sys

import pandas as pd

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gift-eval", "results")
out = sys.argv[1]
ref = sys.argv[2] if len(sys.argv) > 2 else "Timestral-28M"
M, C = "eval_metrics/MASE[0.5]", "eval_metrics/mean_weighted_sum_quantile_loss"
rows = {}
for p in glob.glob(os.path.join(out, "per_config", "*.json")):
    r = json.load(open(p))
    rows[r["dataset"]] = {M: r["metrics"]["MASE[0.5]"], C: r["metrics"]["mean_weighted_sum_quantile_loss"]}
mine = pd.DataFrame(rows).T
sn = pd.read_csv(os.path.join(R, "Seasonal_Naive", "all_results.csv")).set_index("dataset")
pub = pd.read_csv(os.path.join(R, ref, "all_results.csv")).set_index("dataset")
keys = [k for k in mine.index if k in sn.index and k in pub.index]
mine, sn, pub = mine.loc[keys], sn.loc[keys], pub.loc[keys]
g = lambda x: float(math.exp(x.map(math.log).mean()))
print(f"{len(keys)} configs")
for name, col in (("MASE", M), ("CRPS", C)):
    print(f"{name}: this model {g(mine[col] / sn[col]):.4f}   published {ref} {g(pub[col] / sn[col]):.4f}   "
          f"geo-mean ratio {g(mine[col] / pub[col]):.4f}  (below 1 = better)  better on {(mine[col] < pub[col]).sum()}/{len(keys)} configs")
d = pd.DataFrame({"crps_ratio": mine[C] / pub[C], "mase_ratio": mine[M] / pub[M]}).sort_values("crps_ratio")
print(d.round(3).to_string())
