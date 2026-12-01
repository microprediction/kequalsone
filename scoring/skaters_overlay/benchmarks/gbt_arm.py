"""Gradient-boosted-tree baseline: a global quantile regressor on scaled lags of the changes.

One model per quantile level (HistGradientBoostingRegressor, loss="quantile"), trained by gbt_train.py on the TRAIN
families only (learned_split.py), so the validation families stay unseen. Everything the model sees is in the change
coordinate and divided by a causal scale, so one model serves every series and frequency:

    scale_t = rms of the last SCALE_WIN changes before t          (0 -> the series is flat; predict a point mass)
    x_t     = [ch[t-1]/scale, ..., ch[t-NLAG]/scale,              scaled lags
               log scale_t - log scale_{t-16},                    volatility trend
               mean(|ch[t-8:t]|)/scale, mean(|ch[t-32:t]|)/scale, short / medium activity
               share of exact repeats in the last 16,             stickiness
               z of the last 8-sum, z of the last 32-sum]         short / medium drift
    target  = ch[t] / scale_t ; the arm returns scale_t * (monotone-sorted quantiles) through the same fixed-bandwidth
              reconstruction as Timestral q21.

Features at origin t use only ch[:t]. The arm is a plain function ch -> list of Dist for the last TEST steps, like the others.
"""
from __future__ import annotations
import os
import pickle

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HEADS = os.environ.get("GBT_HEADS_DIR", os.path.join(HERE, "gbt_heads"))
NLAG, SCALE_WIN = 16, 64
LEVELS21 = [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99]
NFEAT = NLAG + 6
_TINY = 1e-12


def _rms(w):
    return float(np.sqrt(np.mean(np.square(w)))) if len(w) else 0.0


def features(ch, t):
    """(x, scale) at origin t from ch[:t]; None if there is not enough history. scale == 0 flags a flat window."""
    if t < 40:
        return None
    s = _rms(ch[max(0, t - SCALE_WIN):t])
    if s <= _TINY:
        return None, 0.0
    lags = [ch[t - 1 - i] / s if t - 1 - i >= 0 else 0.0 for i in range(NLAG)]
    s_old = _rms(ch[max(0, t - 16 - SCALE_WIN):t - 16]) if t - 16 > 8 else s
    dvol = float(np.log(s) - np.log(max(s_old, _TINY)))
    w8, w32, w16 = ch[t - 8:t], ch[max(0, t - 32):t], ch[t - 16:t]
    act8 = float(np.mean(np.abs(w8))) / s
    act32 = float(np.mean(np.abs(w32))) / s
    rep = float(np.mean(np.asarray(w16[1:]) == np.asarray(w16[:-1])))
    z8 = float(np.sum(w8)) / (s * np.sqrt(8.0))
    z32 = float(np.sum(w32)) / (s * np.sqrt(len(w32)))
    return np.array(lags + [dvol, act8, act32, rep, z8, z32], np.float32), s


_models = {}


def _load(path):
    if path not in _models:
        with open(path, "rb") as fh:
            _models[path] = pickle.load(fh)            # {"levels": [...], "models": [HGBR per level]}
    return _models[path]


def gbt_quantiles(ch, test, head):
    """(test, 21) array of change quantiles for the last ``test`` origins, or None rows where the window is flat."""
    bundle = _load(head)
    start = len(ch) - test
    rows, scales, idx = [], [], []
    for i in range(test):
        f = features(ch, start + i)
        if f is None or f[0] is None:
            continue
        rows.append(f[0]); scales.append(f[1]); idx.append(i)
    out = np.zeros((test, len(LEVELS21)))
    if rows:
        X = np.stack(rows)
        P = np.stack([m.predict(X) for m in bundle["models"]], axis=1)       # rows x levels, in units of scale
        P = np.sort(P, axis=1)                                                # monotone in the level
        out[idx] = P * np.asarray(scales)[:, None]
    return out, set(idx)
