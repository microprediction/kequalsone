"""A learned portfolio manager over expert predictive densities (skaters benchmarks; queued 2026-11-23).

The pool of arm_adapters.pool_wrap sets its weights from each expert's own recent log score and nothing else. Here a small
network sets them from causal side channels instead: characteristics of the series (repeat share, autocorrelation, variance
ratio, drift, volatility ratio, kurtosis), how far the experts disagree at this step, and their recent score gaps against
laplace. The output is a point on the simplex over the experts (softmax, then a floor so no expert is ever switched off), and
the predictive is the exact mixture, so the training loss is the pooled log score, concave in the weights.

Everything at step t uses only data before y_t. Experts: laplace, fine-tuned Timestral + rep, Warp-R2b (order matters).
Trained by manager_train.py on one half of the VALID families (half_of == "A"), scored on the other half ("B") and on
fresh series; the experts themselves never saw the valid families, so their scores there are out of sample.

    MGR_HEAD  path of the saved head (.npz); setting it (with WARP_HEADS) registers the Mgr-<tag> arms.
"""
from __future__ import annotations
import math
import os
import sys
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

WIN = 64
EPS_W = 0.02                  # weight floor per expert
EW_DECAY = 0.9
NAMES = ["repeat", "ac1", "vr2", "drift", "volratio", "kurt",
         "dq_ft", "dq_wp", "ls_ft", "ls_wp", "ew_ft", "ew_wp"]
NF = len(NAMES)
K = 3                         # laplace, fine-tuned+rep, warp


def half_of(sid):
    """"A" (manager training) or "B" (manager test) for a series of the valid families; by family, stable, no file."""
    import fred_universe as fu
    return "A" if zlib.crc32((fu.family(sid) + "|mgr").encode()) % 2 == 0 else "B"


def dev_of(sid):
    import fred_universe as fu
    return zlib.crc32((fu.family(sid) + "|mgrdev").encode()) % 5 == 0


def series_feats(hist):
    """Six causal characteristics of the previous (up to) 64 changes."""
    h = np.asarray(hist, float)
    n = len(h)
    if n < 8:
        return np.zeros(6)
    rep = float(np.mean(h[1:] == h[:-1]))
    sd = float(h.std())
    if sd < 1e-12:
        return np.array([rep, 0.0, 1.0, 0.0, 1.0, 0.0])
    z = (h - h.mean()) / sd
    ac1 = float(np.mean(z[1:] * z[:-1]))
    s2 = h[1:] + h[:-1]
    vr2 = float(s2.var() / (2.0 * sd ** 2)) if n > 2 else 1.0
    drift = float(abs(h.mean()) / sd * math.sqrt(n))
    s16 = float(h[-16:].std())
    vol = math.log((s16 + 1e-12) / (sd + 1e-12))
    kurt = float(np.mean(z ** 4)) - 3.0
    return np.array([rep, ac1, min(vr2, 5.0), min(drift, 10.0), max(min(vol, 3.0), -3.0), max(min(kurt, 30.0), -3.0)])


def feat_dim(k):
    """6 series features + (median gap, log std ratio, smoothed score gap) for each of the k-1 experts after the first."""
    return 6 + 3 * (k - 1)


def step_feats(hist, q50, std, ew):
    """6 + 3(K-1) features at one step (12 for K=3). q50/std: the K experts' predictive median and std (expert 0 is the
    reference, laplace; order of the rest is fixed by the head); ew: K-1 smoothed score gaps against expert 0."""
    k = len(q50)
    s_lap = max(std[0], 1e-9)
    dq = [max(min((q50[j] - q50[0]) / s_lap, 10.0), -10.0) for j in range(1, k)]
    ls = [max(min(math.log(max(std[j], 1e-9) / s_lap), 5.0), -5.0) for j in range(1, k)]
    return np.concatenate([series_feats(hist), dq, ls, list(ew)]).astype(np.float32)


def update_ew(ew, lp):
    """lp: the K experts' clamped log scores at the step just observed; the gap against expert 0, smoothed."""
    return [EW_DECAY * ew[j - 1] + (1 - EW_DECAY) * max(min(lp[j] - lp[0], 5.0), -5.0) for j in range(1, len(lp))]


class Head:
    """MLP feat_dim(K) -> hidden -> K, numpy forward; weights = floor + (1 - K*floor) * softmax."""

    def __init__(self, W1, b1, W2, b2, mu, sd):
        self.W1, self.b1, self.W2, self.b2, self.mu, self.sd = W1, b1, W2, b2, mu, sd
        self.k = int(W2.shape[1])                 # experts; the head file fixes it

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(z["W1"], z["b1"], z["W2"], z["b2"], z["mu"], z["sd"])

    def weights(self, x):
        x = np.clip((np.asarray(x, float) - self.mu) / self.sd, -6, 6)
        h = np.tanh(x @ self.W1 + self.b1)
        a = h @ self.W2 + self.b2
        a = a - a.max()
        p = np.exp(a); p /= p.sum()
        return EPS_W + (1 - self.k * EPS_W) * p


def mgr_wrap(expert_fns, head, h=1):
    """Per series: the exact mixture of the experts' predictives with weights from ``head``. h=1 only."""
    from arm_adapters import PoolDist, TEST

    def run(ch):
        if h != 1:
            return None
        if len(expert_fns) != head.k:
            raise ValueError(f"head has {head.k} experts, got {len(expert_fns)}")
        runs = [f(ch) for f in expert_fns]
        if any(r is None for r in runs) or len({len(r) for r in runs}) != 1:
            return None
        start = len(ch) - TEST
        y = ch[start:]
        ew = [0.0] * (head.k - 1)
        out = []
        for i in range(len(runs[0])):
            ds = [r[i] for r in runs]
            hist = [float(v) for v in ch[max(0, start + i - WIN):start + i]]
            q50 = [float(d.quantile(0.5)) for d in ds]
            std = [float(d.std) for d in ds]
            w = head.weights(step_feats(hist, q50, std, ew))
            out.append(PoolDist(ds, w))
            lp = []
            for d in ds:
                v = d.logpdf(float(y[i]))
                lp.append(20.0 if v > 20.0 else (-20.0 if not (v >= -20.0) else v))
            ew = update_ew(ew, lp)
        return out
    return run
