"""Re-aggregate canonical per-series verdicts (summarize_canonical.py, CANON_PER_SERIES=1) into continuous vs sticky.
No re-scoring: verdicts and dLL are the pipeline's. sticky = an exact repeat (zero change) among the last 64 targets.
    python split_per_series.py <per_series.csv> <arm>
"""
import csv
import json
import statistics
import sys
from collections import defaultdict

path, arm = sys.argv[1], sys.argv[2]
corpus = {}
with open(f"/Users/petercotton/github/skaters/benchmarks/preds/_corpus_{arm}.jsonl") as fh:
    for line in fh:
        r = json.loads(line)
        corpus[r["sid"]] = r["ch"][-1000:]
rows = defaultdict(lambda: defaultdict(list))
for r in csv.DictReader(open(path)):
    ch = corpus.get(r["series"])
    sub = "sticky" if ch is not None and any(v == 0.0 for v in ch[-64:]) else "continuous"
    rows[sub][r["model"]].append(r)
for sub in ("continuous", "sticky"):
    for m, rs in sorted(rows[sub].items()):
        w = sum(r["verdict"] == "W" for r in rs); d = sum(r["verdict"] == "D" for r in rs); l = sum(r["verdict"] == "L" for r in rs)
        print(f"{sub:10s} {m:12s} n={len(rs):4d} W/D/L {w}/{d}/{l}  med dLL {statistics.median(float(r['dLL']) for r in rs):+.4f}"
              f"  med CRPS {statistics.median([float(r['crps_ratio']) for r in rs if r['crps_ratio']] or [float('nan')]):.4f}")
