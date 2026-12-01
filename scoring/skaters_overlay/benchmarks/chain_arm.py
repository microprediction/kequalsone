"""Chains of skaters transforms around a foundation model: A - B - C - [model] - C^-1 - B^-1 - A^-1, scored one step ahead.
Operators and the forward pass are in chain_ops.py (see its docstring); this file adds the model and the arm.

    Chain(a>b>c)(q21)   with operators named in chain_ops.OPS, e.g. Chain(diff)(q21), Chain(frac0.5>std)(q21)

Env: CHAIN_SIZE (28M), CHAIN_CKPT (a fine-tuned checkpoint instead of the released model), CHAIN_SEASON (period for sdiff, 52).
"""
from __future__ import annotations
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arm_adapters as aa  # noqa: E402
from chain_ops import OPS, run_chain, chain_names, spec, SIZE, CKPT  # noqa: E402,F401


def chain_quantile_rows(ch, names, predict, test=None):
    """Next-change quantiles at each of the last ``test`` origins, or None where the chain is undefined. ``predict`` maps a
    (rows, CTX) array of transformed contexts to (rows, 21) quantiles of the next transformed value."""
    test = aa.TEST if test is None else test
    n = len(ch)
    levels = aa.level_series(ch)                    # the actual level (log level for a log-differenced series) when run_arm set it
    xs, ms, ss = run_chain(levels, names)
    L = len(names)
    origins = list(range(n - test, n))
    ctx, ok = [], []
    for t in origins:
        w = xs[L][t - aa.CTX:t]
        good = len(w) == aa.CTX and np.all(np.isfinite(w)) and all(np.isfinite(ms[k][t]) and ss[k][t] > 0 for k in range(L))
        ok.append(bool(good))
        ctx.append(w if good else np.zeros(aa.CTX))
    q = np.asarray(predict(np.asarray(ctx, np.float32)), float)
    rows = []
    for i, t in enumerate(origins):
        if not ok[i]:
            rows.append(None)
            continue
        v = q[i]
        for k in range(L - 1, -1, -1):
            v = ms[k][t] + ss[k][t] * v
        rows.append(np.sort(v - levels[t - 1]))
    return rows


def _model_predict(ctx):
    return aa.timestral_quantiles_from_contexts(ctx, h=1, size=SIZE, ckpt=CKPT)


def chain_dists(ch, names, h=1, predict=None):
    if h != 1:
        return None
    try:
        rows = chain_quantile_rows(ch, names, predict or _model_predict)
        if any(r is None for r in rows):
            print(f"  chain {'>'.join(names)}: undefined at {sum(r is None for r in rows)} origins", flush=True)
            return None
        sp = float(os.environ.get("FM_Q_SPACING", "0.5"))
        return [aa.fixed_bandwidth_quantile_dist(aa.LEVELS21, r, spacing_multiplier=sp) for r in rows]
    except Exception as e:                                   # noqa: BLE001
        print(f"  chain failed: {e}", flush=True)
        return None
