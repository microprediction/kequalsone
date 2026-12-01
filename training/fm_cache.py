"""Cache the frozen foundation model's one-step quantiles at every position of the weekly train-family series, so a corrector
can be trained on its own forecasts without re-running the model.

    SKATERS=~/skaters FM_DEVICE=cpu OMP_NUM_THREADS=8 python training/fm_cache.py      # -> runs/fm_cache/timestral28_weekly.npz

Per series (last HIST changes): positions t = CTX .. n-1, each forecast from ch[t-CTX:t] (teacher forcing), capped at the last
MAXPOS positions. Stores q (float32, rows x 21), the realised change at each position, series index, position index, and the
series' change arrays (float64) so windows can be rebuilt.
"""
from __future__ import annotations
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SK = os.environ.get("SKATERS", os.path.join(os.path.dirname(HERE), "..", "skaters"))
sys.path.insert(0, os.path.join(SK, "benchmarks")); sys.path.insert(0, os.path.join(SK, "src"))
import arm_adapters as aa                                  # noqa: E402
from learned_split import split_of                         # noqa: E402

ARM = os.environ.get("FM_ARM", "weekly")
SIZE = os.environ.get("FM_SIZE", "28M")
CKPT = os.environ.get("FM_CKPT") or None
SPLIT = os.environ.get("FM_SPLIT", "train")
MAXPOS = int(os.environ.get("FM_MAXPOS", 700))
HIST, CTX = 1000, aa.CTX
OUT = os.path.join(HERE, "runs", "fm_cache", f"timestral{SIZE}_{ARM}_{SPLIT}.npz")


def main():
    import torch
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    series, Q, Y, SID, POS, NAMES = [], [], [], [], [], []
    t0 = time.time(); done = 0
    with open(os.path.join(SK, "benchmarks", "preds", f"_corpus_{ARM}.jsonl")) as fh:
        for line in fh:
            r = json.loads(line)
            if split_of(r["sid"]) != SPLIT:
                continue
            ch = np.asarray(r["ch"][-HIST:], dtype=np.float64)
            n = len(ch)
            if n < CTX + 80:
                continue
            pos = np.arange(max(CTX, n - MAXPOS), n)
            ctx = torch.tensor(np.stack([ch[t - CTX:t] for t in pos]), dtype=torch.float32)
            q = aa.timestral_quantiles_from_contexts(ctx, h=1, size=SIZE, ckpt=CKPT)
            k = len(series)
            NAMES.append(r["sid"]); series.append(ch); Q.append(np.asarray(q, np.float32)); Y.append(ch[pos]); SID.append(np.full(len(pos), k)); POS.append(pos)
            done += 1
            if done % 50 == 0:
                print(f"[fm_cache] {done} series, {sum(len(p) for p in POS)} positions ({time.time() - t0:.0f}s)", flush=True)
    off = np.cumsum([0] + [len(s) for s in series])
    np.savez(OUT, q=np.concatenate(Q), y=np.concatenate(Y), sid=np.concatenate(SID), pos=np.concatenate(POS),
             ch=np.concatenate(series), off=off, ctx=CTX, names=np.array(NAMES))
    print(f"[fm_cache] wrote {OUT}: {done} series, {len(np.concatenate(Y))} positions ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
