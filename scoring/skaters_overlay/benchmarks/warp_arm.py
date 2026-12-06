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

    def __init__(self, base, w, delta=None):
        self.base = base
        self.w = np.asarray(w, dtype=float)
        self.B = len(self.w)
        self.cum = np.concatenate([[0.0], np.cumsum(self.w)])
        self._q = None
        self.delta = delta                                # atom half-width; None = the point convention (no atom treatment)

    def _atom_log_ratio(self, y):
        """log(P*(atom)/P(atom)) if y is an atom of the base (warp_train.atom_interval), else None."""
        if self.delta is None:
            return None
        import warp_train as W
        a, b = W.atom_interval(self.base, y, self.delta)
        if a is None:
            return None
        ov = W.overlap_weights(np.array([a]), np.array([b]), self.B)[0]
        return math.log(max(self.B * float(np.dot(self.w, ov)), 1e-300))

    def cum_at(self, u):
        """warped probability below laplace-probability level u."""
        k = self._bin(u) if 0.0 < u < 1.0 else min(max(int(u * self.B), 0), self.B - 1)
        return float(self.cum[k] + self.w[k] * (u * self.B - k))

    def r_avg(self, a, b):
        """average of r = B w over laplace-probability interval [a, b] (the bin's value if the interval is degenerate)."""
        if b - a < 1e-12:
            return self.B * float(self.w[self._bin(a)])
        import warp_train as W
        ov = W.overlap_weights(np.array([a]), np.array([b]), self.B)[0]
        return self.B * float(np.dot(self.w, ov))

    def _bin(self, u):
        # the heads were fit on float32 PITs (warp_train tapes); bin in the same precision. At a symmetric laplace atom
        # u = 0.49999999999999994 in float64 but 0.5 in float32, i.e. the other side of the bin boundary at 1/2.
        return min(max(int(float(np.float32(u)) * self.B), 0), self.B - 1)

    def logpdf(self, y):
        lp = self.base.logpdf(y)
        if not math.isfinite(lp):
            return lp
        lp = max(lp, _FLOOR)                              # as in the training tape
        at = self._atom_log_ratio(y)
        if at is not None:                                # at an atom: laplace's value times P*(atom) / P(atom)
            return lp + at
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


class MixDist:
    """An explicit atom at a zero change (warp_atom_mix.py): P(y = 0) = pi, and (1 - pi) times the warped laplace with the
    repeat window A = [-delta, delta] cut out and renormalised elsewhere.

    logpdf is laplace's own value plus the proper increment over laplace on the mixed measure (A as one point):
    log(pi / P_lap(A)) at a repeat, log((1 - pi) / (1 - P_warp(A))) + log r(y) elsewhere (r atom-averaged if laplace has an
    atom at y). So the canonical dLL against laplace is that increment, as for WARP_ATOM_SCORE=avg. Where laplace has no
    atom at 0, P_lap(A) ~ 2 delta p_lap(0): the gain at a repeat there depends on delta (the convention caveat)."""

    def __init__(self, warp, pi, delta):
        self.w = warp                                     # a WarpDist (identity weights for the laplace-continuous mix)
        self.base = warp.base
        self.pi = float(pi); self.delta = float(delta)
        self.a = min(max(self.base.cdf(-delta), 0.0), 1.0); self.b = min(max(self.base.cdf(delta), 0.0), 1.0)
        self.PL = max(self.b - self.a, 1e-12)
        self.Fa = warp.cum_at(self.a); self.Fb = warp.cum_at(self.b)
        self.m = min(max(self.Fb - self.Fa, 0.0), 1 - 1e-9)
        self.PW = max(self.PL * warp.r_avg(self.a, self.b), 1e-12)
        self._q = None

    def logpdf(self, y):
        lp = self.base.logpdf(y)
        if not math.isfinite(lp):
            return lp
        lp = max(lp, _FLOOR)
        if y == 0.0:
            return lp + math.log(self.pi / self.PL)
        import warp_train as W
        ua, ub = W.atom_interval(self.base, y, self.w.delta if self.w.delta is not None else self.delta)
        if ua is not None:
            r = self.w.r_avg(ua, ub)
        else:
            u = min(max(self.base.cdf(y), 1e-9), 1 - 1e-9)
            r = self.w.B * self.w.w[self.w._bin(u)]
        return lp + math.log((1 - self.pi) / max(1 - self.PW, 1e-12)) + math.log(max(r, 1e-300))

    def cdf(self, y):
        Fy = self.w.cdf(y)
        if y < -self.delta:
            g = Fy / (1 - self.m)
        elif y > self.delta:
            g = (Fy - self.m) / (1 - self.m)
        else:
            g = self.Fa / (1 - self.m)
        return self.pi * (y >= 0.0) + (1 - self.pi) * min(max(g, 0.0), 1.0)

    def quantile(self, p):
        pi, m = self.pi, self.m
        c0 = (1 - pi) * self.Fa / (1 - m)
        if c0 <= p < c0 + pi:
            return 0.0
        v = p / (1 - pi) if p < c0 else (p - pi) / (1 - pi)
        t = v * (1 - m); t = t if t < self.Fa else t + m
        return self.w.quantile(min(max(t, 1e-9), 1 - 1e-9))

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


def _atom_head():
    if "atom" not in _heads:
        import pickle
        import warp_atom_mix as M
        with open(f"{os.environ['WARP_HEADS']}atom.pkl", "rb") as fh:
            _heads["atom"] = pickle.load(fh)
        _mods["mix"] = M
    return _heads["atom"], _mods["mix"]


def _mix(ch, wds, rows, fb=False, rung=""):
    """Wrap one-step WarpDists in MixDist with the atom head's pi (features as in warp_atom_mix: repeat history, laplace's
    mass at 0 as recorded on the atom tape, Timestral's quantiles). WARP_MIX_SIDECAR: append pi, P_lap(A), P_warp(A) and
    the repeat outcome per row (for the repeat Brier, which the canonical CSV has no column for)."""
    head, M = _atom_head()
    W = _warp(); sc = W.running_scale(ch)
    deltas = [W.atom_delta(sc[i]) for i in rows]
    ra, rb = [], []
    for d, dl in zip(_last["dists"], deltas):
        a, b = W.atom_interval(d, 0.0, dl)
        ra.append(np.nan if a is None else a); rb.append(np.nan if b is None else b)
    s = dict(ra=np.array(ra), rb=np.array(rb), X_q=_last.get("X_q"))
    if s["X_q"] is None:
        _features(ch, "R2a"); s["X_q"] = _last["X_q"]
    M.PI_MIN = head["pi_min"]
    pi = M.predict(head, M.FEATS[head["features"]](s, M.history(np.asarray(ch, dtype=float), rows)))
    out = [MixDist(wd, p, dl) for wd, p, dl in zip(wds, pi, deltas)]
    if fb:
        out = [MixDist(wd, M.fallback(md.pi, md.PL), dl) for wd, md, dl in zip(wds, out, deltas)]
    side = os.environ.get("WARP_MIX_SIDECAR", "")
    if side:
        import zlib
        key = zlib.crc32(np.asarray(ch, dtype=float).tobytes())
        with open(side, "a") as fh:
            for i, md in zip(rows, out):
                fh.write(f"{rung},{key},{i},{md.pi:.10g},{md.PL:.10g},{md.PW:.10g},{int(ch[i + 1] == 0.0)}\n")
    return out


def _features(ch, rung):
    """(laplace Dists for the scored rows, feature matrix for this rung). One laplace pass + one Timestral
    pass per series, shared by the rungs."""
    # the whole series, not a summary: (len, first, last, sum) collided for sticky series that start and end on a
    # repeat with zero net change, and the arm then scored the previous series' predictives (27 weekly fresh series)
    key = np.asarray(ch, dtype=float).tobytes()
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


def _deltas(ch, rows):
    """Atom half-width per scored row (warp_train.atom_delta of the causal scale), or None per row unless
    WARP_ATOM_SCORE=avg (then atoms are scored by P*(atom)/P(atom), the proper score; see warp_train)."""
    if os.environ.get("WARP_ATOM_SCORE", "") != "avg":
        return [None] * len(rows)
    W = _warp(); sc = W.running_scale(ch)
    return [W.atom_delta(sc[i]) for i in rows]


def warp_dists(ch, h=1, rung="R2b"):
    """The last TEST one-step predictives for ``ch`` under the given rung, as WarpDist objects.
    Rungs: R1 / R2a / R2b (NN heads), PT / PF / PT2 / PF2 (partition tree / forest), I (identity: laplace through the
    WarpDist machinery, e.g. its 100-level CRPS). A suffix "_ar" selects the heads fit on atom-randomised PITs."""
    if h != 1:
        return None                                       # the head was trained on one-step PITs
    if rung.endswith("_atom") or rung.endswith("_atomfb"):  # e.g. "R2a_ar_atom": that warp + an explicit atom at a repeat
        fb = rung.endswith("_atomfb")                     # fb: pi = laplace's own mass in A where that is >= 1 - 1e-6
        wds = warp_dists(ch, h, rung[:-7] if fb else rung[:-5])
        return None if wds is None else _mix(ch, wds, _last["rows"], fb=fb, rung=rung)
    base = rung[:-3] if rung.endswith("_ar") else rung
    if base == "I":
        dists, _ = _features(ch, "R1")
        return [WarpDist(d, np.full(20, 1 / 20), dl) for d, dl in zip(dists, _deltas(ch, _last["rows"]))]
    if base in ("PT", "PF", "PT2", "PF2"):                # PT/PF: laplace state (as R1); PT2/PF2: + Timestral quantiles (as R2a)
        try:
            dists, X = _features(ch, "R2a" if base.endswith("2") else "R1")
            m = _partition(rung)
            w = m["model"].bin_weights(X)
            lam = float(m["lam"])
            w = (1.0 - lam) / w.shape[1] + lam * w
            return [WarpDist(d, wi, dl) for d, wi, dl in zip(dists, w, _deltas(ch, _last["rows"]))]
        except Exception as e:                            # noqa: BLE001
            print(f"  warp {rung} failed: {type(e).__name__}: {e}", flush=True)
            return None
    try:
        import torch
        dists, X = _features(ch, base)
        head, ck = _head(rung)
        x = torch.from_numpy(np.clip((X - ck["mu"]) / ck["sd"], -6, 6).astype(np.float32))
        with torch.no_grad():
            w = torch.softmax(head.logits(x, len(x)), dim=-1).numpy().astype(float)
        a = float(ck["alpha"])
        w = (1.0 - a) / w.shape[1] + a * w                # r = (1 - alpha) + alpha * r_head, in bin weights
        return [WarpDist(d, wi, dl) for d, wi, dl in zip(dists, w, _deltas(ch, _last["rows"]))]
    except Exception as e:                                # noqa: BLE001
        print(f"  warp {rung} failed: {type(e).__name__}: {e}", flush=True)
        return None
