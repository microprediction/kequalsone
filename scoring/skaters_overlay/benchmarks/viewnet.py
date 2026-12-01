"""ViewNet: the fractional-difference views are the first layer of the network (idea 2026-12-01).

Layer 1 (frozen): the released model run on a grid of (1-B)^d views of the series, each view's quantiles transported back to the
next change (arm_adapters.frac_view: exact at one step). Layer 2 (learned, small): a head that sees all K transported quantile
vectors and returns the final 21 quantiles, as the consensus (mean over views) plus a learned residual. The residual layer is
zero-initialised, so the head starts as the plain consensus ("ViewMean"), and everything is in units of a causal scale, so one head
serves every series. Everything at origin t uses only data before t.

    ViewMean(q21)   the consensus alone (the ablation: what averaging the views gives without any learning)
    ViewNet(q21)    consensus + learned residual (head from viewnet_train.py, env VN_HEAD)

Env: VN_GRID ("0,0.5,1,1.5"), VN_HEAD (npz), VN_SIZE ("28M"), VN_CKPT (a fine-tuned checkpoint instead of the released model).
"""
from __future__ import annotations
import hashlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arm_adapters as aa  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
GRID = [float(x) for x in os.environ.get("VN_GRID", "0,0.5,1,1.5").split(",")]
HEAD = os.environ.get("VN_HEAD", os.path.join(HERE, "vn_heads", "vn_weekly.npz"))
SIZE = os.environ.get("VN_SIZE", "28M")
CKPT = os.environ.get("VN_CKPT") or None
SCALE_WIN = 64
NSIDE = 4


def view_quantiles(ch, origins, grid=None, size=None, ckpt=None):
    """(len(origins), K, 21): for each origin t, each view's quantiles of the NEXT CHANGE ch[t], from ch[:t] only."""
    import torch
    grid = GRID if grid is None else grid
    size = size or SIZE
    ckpt = ckpt if ckpt is not None else CKPT
    origins = [int(t) for t in origins]
    out = []
    for d in grid:
        yv, shift = aa.frac_view(ch, d)
        ctx = torch.stack([torch.tensor(yv[t - aa.CTX:t], dtype=torch.float32) for t in origins])
        q = np.asarray(aa.timestral_quantiles_from_contexts(ctx, h=1, size=size, ckpt=ckpt), dtype=float)
        out.append(q - shift[origins, None])
    return np.stack(out, axis=1)


_memo = {}


def view_quantiles_cached(ch, origins, grid=None):
    key = (hashlib.md5(np.asarray(ch, dtype=float).tobytes()).hexdigest(), tuple(origins), tuple(GRID if grid is None else grid), SIZE, CKPT)
    if key not in _memo:
        if len(_memo) > 4:
            _memo.clear()
        _memo[key] = view_quantiles(ch, origins, grid)
    return _memo[key]


def scale_at(ch, t):
    w = np.asarray(ch[max(0, t - SCALE_WIN):t], dtype=float)
    return float(np.sqrt(np.mean(w * w))) if len(w) else 0.0


def side_features(ch, t, s):
    """Four causal numbers at origin t: repeat share (last 16), last change / s, log s - log s(16 earlier), log s."""
    w16 = np.asarray(ch[max(0, t - 17):t], dtype=float)
    rep = float(np.mean(w16[1:] == w16[:-1])) if len(w16) > 1 else 0.0
    last = float(ch[t - 1]) / s if t > 0 else 0.0
    s_old = scale_at(ch, t - 16) if t > 40 else s
    dvol = float(np.log(s) - np.log(max(s_old, 1e-12)))
    return np.array([rep, np.clip(last, -10, 10), np.clip(dvol, -5, 5), np.clip(np.log(s), -30, 30) / 10.0], np.float32)


def head_input(Q, s, side):
    """Feature vector for one row: consensus in scale units, each view's deviation from it, and the side features."""
    cons = Q.mean(axis=0)
    return np.concatenate([cons / s, ((Q - cons) / s).ravel(), side]).astype(np.float32), cons


class Head:
    """A numpy MLP (ReLU) mapping head_input -> 21 residuals in scale units; the last layer starts at zero."""
    def __init__(self, path):
        z = np.load(path)
        self.W = [z[f"W{i}"] for i in range(3)]
        self.b = [z[f"b{i}"] for i in range(3)]
        self.K = int(z["K"])

    def __call__(self, x):
        h = np.maximum(x @ self.W[0] + self.b[0], 0.0)
        h = np.maximum(h @ self.W[1] + self.b[1], 0.0)
        return h @ self.W[2] + self.b[2]


_head = {}


def _quantile_rows(ch, learned):
    n = len(ch)
    origins = list(range(n - aa.TEST, n))
    Q = view_quantiles_cached(ch, origins)
    rows = []
    head = None
    if learned:
        if HEAD not in _head:
            _head[HEAD] = Head(HEAD)
        head = _head[HEAD]
        if head.K != len(GRID):
            raise ValueError(f"head was trained for K={head.K} views, VN_GRID has {len(GRID)}")
    for i, t in enumerate(origins):
        s = scale_at(ch, t)
        cons = Q[i].mean(axis=0)
        if s <= 1e-12:
            rows.append(cons)
            continue
        if head is None:
            rows.append(cons)
        else:
            x, cons = head_input(Q[i], s, side_features(ch, t, s))
            rows.append(np.sort(cons + s * head(x)))
    return rows


def viewmean_dists(ch, h=1):
    if h != 1:
        return None
    try:
        sp = float(os.environ.get("FM_Q_SPACING", "0.5"))
        return [aa.fixed_bandwidth_quantile_dist(aa.LEVELS21, np.sort(r), spacing_multiplier=sp) for r in _quantile_rows(ch, False)]
    except Exception as e:                                 # noqa: BLE001
        print(f"  viewmean failed: {e}", flush=True); return None


def viewnet_dists(ch, h=1):
    if h != 1:
        return None
    try:
        sp = float(os.environ.get("FM_Q_SPACING", "0.5"))
        return [aa.fixed_bandwidth_quantile_dist(aa.LEVELS21, r, spacing_multiplier=sp) for r in _quantile_rows(ch, True)]
    except Exception as e:                                 # noqa: BLE001
        print(f"  viewnet failed: {e}", flush=True); return None
