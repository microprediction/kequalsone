"""Train the global gradient-boosted quantile baseline (gbt_arm.py) on the TRAIN families of the cached corpora.

    GBT_CORPORA=weekly,monthly GBT_PER=150 python3 benchmarks/gbt_train.py     # -> benchmarks/gbt_heads/gbt_<tag>.pkl

Origins are sampled uniformly from each series (the whole history, since train families never appear in the validation
half); rows are scaled by the causal scale, so one model serves every frequency. Needs scikit-learn (system python).
"""
from __future__ import annotations
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import gbt_arm as G                                       # noqa: E402
from learned_split import split_of                        # noqa: E402

CORPORA = [c for c in os.environ.get("GBT_CORPORA", "weekly,monthly").split(",") if c]
PER = int(os.environ.get("GBT_PER", 150))                 # origins sampled per series
TAG = os.environ.get("GBT_TAG", "w+m")
ITERS = int(os.environ.get("GBT_ITERS", 200))
SEED = int(os.environ.get("GBT_SEED", 0))
HIST = 1000


def build():
    rng = np.random.default_rng(SEED)
    X, Y = [], []
    for c in CORPORA:
        n_series = 0
        with open(os.path.join(HERE, "preds", f"_corpus_{c}.jsonl")) as fh:
            for line in fh:
                r = json.loads(line)
                if split_of(r["sid"]) != "train":
                    continue
                ch = [float(v) for v in r["ch"][-HIST:]]
                if len(ch) < 100:
                    continue
                n_series += 1
                ts = rng.choice(np.arange(40, len(ch)), size=min(PER, len(ch) - 40), replace=False)
                for t in ts:
                    f = G.features(ch, int(t))
                    if f is None or f[0] is None:
                        continue
                    X.append(f[0]); Y.append(ch[int(t)] / f[1])
        print(f"[gbt_train] {c}: {n_series} train series, {len(X)} rows so far", flush=True)
    return np.stack(X), np.asarray(Y, np.float32)


def main():
    from sklearn.ensemble import HistGradientBoostingRegressor
    X, Y = build()
    Y = np.clip(Y, -50, 50)                                # a few scale-collapse outliers; pinball is robust, trees split cleaner
    models = []
    for q in G.LEVELS21:
        t0 = time.time()
        m = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=ITERS, learning_rate=0.05,
                                          max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=1.0,
                                          early_stopping=True, validation_fraction=0.1, random_state=SEED)
        m.fit(X, Y)
        models.append(m)
        print(f"[gbt_train] q={q:.2f}  iters={m.n_iter_}  ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(G.HEADS, exist_ok=True)
    path = os.path.join(G.HEADS, f"gbt_{TAG}.pkl")
    with open(path, "wb") as fh:
        pickle.dump({"levels": G.LEVELS21, "models": models}, fh)
    print(f"[gbt_train] wrote {path}  rows={len(X)}", flush=True)


if __name__ == "__main__":
    main()
