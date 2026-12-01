"""Compact training corpus from the downloaded GIFT-Eval pretraining data (Salesforce/GiftEvalPretrain; built to avoid
overlap with the benchmark's test windows). Run in the gift_harness venv (it has pyarrow):

    gift_harness/venv/bin/python gift_prep.py [per_dataset=300] [keep_last=700]

Per dataset directory: up to ``per_dataset`` series, evenly spaced by index (no hand picking), first variate of a multivariate
series, the last ``keep_last`` values, series with at least 200 values. NaNs are kept (the trainer masks them). Writes
runs/gift_pretrain_corpus.npz: vals (concatenated float32), off (offsets), ds (dataset name per series), freq.
"""
import glob
import os
import sys

import numpy as np
import pyarrow as pa

HERE = os.path.dirname(os.path.abspath(__file__))
PER = int(sys.argv[1]) if len(sys.argv) > 1 else 300
KEEP = int(sys.argv[2]) if len(sys.argv) > 2 else 700
ROOT = os.path.join(HERE, "runs", "gift_pretrain")


def read(f):
    with pa.memory_map(f) as s:
        try:
            return pa.ipc.open_stream(s).read_all()
        except Exception:
            return pa.ipc.open_file(s).read_all()


vals, off, ds, freq = [], [0], [], []
for d in sorted(glob.glob(f"{ROOT}/*/")):
    name = os.path.basename(d.rstrip("/"))
    files = sorted(glob.glob(f"{d}/*.arrow"))
    if not files:
        continue
    tabs = [read(f) for f in files]
    flat = [(t, j) for t in tabs for j in range(t.num_rows)]
    n = len(flat)
    step = max(1, n // PER)
    got = 0
    for i in range(0, n, step):
        if got >= PER:
            break
        t, j = flat[i]
        x = t.column("target")[j].as_py()
        v = x[0] if isinstance(x[0], list) else x
        v = np.asarray([np.nan if z is None else z for z in v], np.float32)[-KEEP:]
        if len(v) < 200 or np.isfinite(v).mean() < 0.9 or not np.isfinite(v).any():
            continue
        vals.append(v); off.append(off[-1] + len(v)); ds.append(name); freq.append(str(t.column("freq")[j]))
        got += 1
    print(f"{name}: {got} of {n}", flush=True)
np.savez(os.path.join(HERE, "runs", "gift_pretrain_corpus.npz"), vals=np.concatenate(vals), off=np.asarray(off),
         ds=np.asarray(ds), freq=np.asarray(freq))
print("series", len(ds), "values", off[-1])
