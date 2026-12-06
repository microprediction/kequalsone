"""Canonical arms "Warp-R1", "Warp-R2a", "Warp-R2b": laplace's predictive density, re-weighted in its own
probability coordinates by a small learned head (trained by warp_train.py; skaters STUDIES.md I1).

    p(y) = p_laplace(y) * r(F_laplace(y) | x),   r piecewise constant on B equal-width bins of [0, 1]

so the predictive is laplace's density times B * w[bin(F(y))], where w is the head's softmax over bins
(shrunk toward uniform by the dev-chosen alpha). The rungs differ only in what the head sees:

    Warp-R1   laplace's own state (recent normalised innovations, volatility surprise, predictive shape)
    Warp-R2a  + Timestral's 21 quantiles mapped through laplace's CDF
    Warp-R2b  + Timestral's decoder state at the forecast query (input of its quantile head)

Everything at step t uses only data before y_t. Heads are trained by ``warp.py ladder`` on the train
families only (dev slice carved from them) and scored here on the valid families, one canonical row per
(series, step) like every other arm.

Heads are trained by warp_train.py (tapes -> t5 -> ladder) and saved in benchmarks/warp_heads/.
Environment:
    WARP_HEADS  path prefix of the saved heads: <prefix><rung>.pt, e.g. benchmarks/warp_heads/warp_weekly_h1000_
                (the heads were trained on series clipped to the last 1000 values, as run_arm.py clips them).
                Setting it registers the Warp-* arms; without it nothing here is imported.

mean/std/CRPS of the warped density are computed from 100 quantile levels of it (the warped density has no
closed form for them); log score, coverage and quantiles are exact. At the identity head the CRPS agrees
with laplace's closed form to within the check in tests/test_warp_arm.py.
"""
from __future__ import annotations
import bisect
import math
import os
import sys

import numpy as np

TEST = int(os.environ.get("FM_TEST", 64))
_NP = 100                                           # quantile levels for mean / std / crps
_P = (np.arange(_NP) + 0.5) / _NP
_FLOOR = -20.0
_mods = {}
_heads = {}
_last = {}


def _warp():
    """warp_train: laplace's tape (pit_tape), the head, and Timestral's frozen features."""
    if "warp" not in _mods:
        import warp_train
        _mods["warp"] = warp_train
    return _mods["warp"]


def _timestral():
    if "model" not in _mods:
        _mods["model"], _mods["device"] = _warp().load_timestral()
    return _mods["model"], _mods["device"]


def _head(rung):
    if rung not in _heads:
        import torch
        W = _warp()
        path = f"{os.environ['WARP_HEADS']}{rung}.pt"
        ck = torch.load(path, map_location="cpu", weights_only=False)
        head = W.make_head(ck["n_feat"], hidden=ck["hidden"], nbins=ck["nbins"])
        head.load_state_dict(ck["state"]); head.eval()
        _heads[rung] = (head, ck)
    return _heads[rung]


class WarpDist:
    """laplace's Dist re-weighted over probability bins; the interface the canonical writer reads."""

    def __init__(self, base, w):
        self.base = base
        self.w = np.asarray(w, dtype=float)
        self.B = len(self.w)
        self.cum = np.concatenate([[0.0], np.cumsum(self.w)])
        self._q = None

    def _bin(self, u):
        return min(max(int(u * self.B), 0), self.B - 1)

    def logpdf(self, y):
        lp = self.base.logpdf(y)
        if not math.isfinite(lp):
            return lp
        lp = max(lp, _FLOOR)                              # as in the training tape
        u = min(max(self.base.cdf(y), 1e-9), 1 - 1e-9)
        return lp + math.log(self.B * self.w[self._bin(u)])

    def cdf(self, y):
        u = min(max(self.base.cdf(y), 0.0), 1.0)
        k = self._bin(u)
        return float(self.cum[k] + self.w[k] * (u * self.B - k))

    def quantile(self, p):
        p = min(max(p, 1e-9), 1 - 1e-9)
        k = min(max(bisect.bisect_right(self.cum, p) - 1, 0), self.B - 1)
        u = (k + (p - self.cum[k]) / self.w[k]) / self.B
        return self.base.quantile(min(max(u, 1e-9), 1 - 1e-9))

    def _grid(self):
        if self._q is None:
            self._q = np.array([self.quantile(float(p)) for p in _P])
        return self._q

    @property
    def mean(self):
        return float(self._grid().mean())

    @property
    def std(self):
        return float(self._grid().std())

    def crps(self, y):
        q = self._grid()
        return float(2.0 * np.mean(((y < q).astype(float) - _P) * (q - y)))


def _features(ch, rung):
    """(laplace Dists for the scored rows, feature matrix for this rung). One laplace pass + one Timestral
    pass per series, shared by the rungs."""
    key = (len(ch), float(ch[0]), float(ch[-1]), float(sum(ch)))
    if _last.get("key") != key:
        W = _warp()
        n_t = len(ch) - 1
        rows = list(range(n_t - TEST, n_t))              # row i forecasts ch[i+1]; the last TEST targets
        tp = W.pit_tape(ch, keep=rows)
        _last.clear()
        _last.update(key=key, rows=rows, dists=[tp["dists"][i] for i in rows], X_lap=tp["X"][rows])
    if rung != "R1" and "X_q" not in _last:
        W = _warp(); model, device = _timestral()
        Uq, H = W.timestral_features(model, device, ch, {i: d for i, d in zip(_last["rows"], _last["dists"])},
                                     _last["rows"])
        _last["X_q"] = np.vectorize(W._z)(Uq).astype(np.float32)
        _last["X_h"] = H.astype(np.float32)
    blocks = {"R1": ("X_lap",), "R2a": ("X_lap", "X_q"), "R2b": ("X_lap", "X_q", "X_h")}[rung]
    return _last["dists"], np.concatenate([_last[b] for b in blocks], 1)


def _partition(rung):
    """The partition tree ("PT") or forest ("PF") warp (partition_warp.py, fit by warp_pt_train.py), with its shrinkage."""
    if rung not in _heads:
        import pickle
        with open(f"{os.environ['WARP_HEADS']}{rung}.pkl", "rb") as fh:
            _heads[rung] = pickle.load(fh)
    return _heads[rung]


def warp_dists(ch, h=1, rung="R2b"):
    """The last TEST one-step predictives for ``ch`` under the given rung, as WarpDist objects."""
    if h != 1:
        return None                                       # the head was trained on one-step PITs
    if rung in ("PT", "PF", "PT2", "PF2"):                # PT/PF: laplace state (as R1); PT2/PF2: + Timestral quantiles (as R2a)
        try:
            dists, X = _features(ch, "R2a" if rung.endswith("2") else "R1")
            m = _partition(rung)
            w = m["model"].bin_weights(X)
            lam = float(m["lam"])
            w = (1.0 - lam) / w.shape[1] + lam * w
            return [WarpDist(d, wi) for d, wi in zip(dists, w)]
        except Exception as e:                            # noqa: BLE001
            print(f"  warp {rung} failed: {type(e).__name__}: {e}", flush=True)
            return None
    try:
        import torch
        dists, X = _features(ch, rung)
        head, ck = _head(rung)
        x = torch.from_numpy(np.clip((X - ck["mu"]) / ck["sd"], -6, 6).astype(np.float32))
        with torch.no_grad():
            w = torch.softmax(head.logits(x, len(x)), dim=-1).numpy().astype(float)
        a = float(ck["alpha"])
        w = (1.0 - a) / w.shape[1] + a * w                # r = (1 - alpha) + alpha * r_head, in bin weights
        return [WarpDist(d, wi) for d, wi in zip(dists, w)]
    except Exception as e:                                # noqa: BLE001
        print(f"  warp {rung} failed: {type(e).__name__}: {e}", flush=True)
        return None
