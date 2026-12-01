"""Canonical arm: Timestral-28M with the self-evaluation corrector (kequalsone.online.SelfEvalFM) on its own forecasts.

    TimestralSE(q21)       FMSE_HEAD = .../runs/fmse/<tag>/corr.pt

For each series the model is run (teacher forced) at the 128 positions before the first test origin and at every test origin, so
each origin's corrector sees the model's PITs and errors over the 128 steps before it. Same q21 reconstruction as the plain arm.
kequalsone/src must be importable (KEQUALSONE, default ../../kequalsone).
"""
from __future__ import annotations
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
KQ = os.environ.get("KEQUALSONE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "kequalsone"))
sys.path.insert(0, os.path.join(KQ, "src"))
import arm_adapters as aa  # noqa: E402

PIN = int(os.environ.get("FMSE_P", 128))
SIZE = os.environ.get("FMSE_SIZE", "28M")
CKPT = os.environ.get("FMSE_CKPT") or None
_m = {}


def _model():
    import torch
    from kequalsone.online import SelfEvalFM
    path = os.environ["FMSE_HEAD"]
    if path not in _m:
        m = SelfEvalFM(aa.CTX, per_level=os.environ.get("FMSE_PER_LEVEL", "0") == "1")
        m.load_state_dict(torch.load(path, map_location="cpu")); m.eval()
        _m[path] = m
    return _m[path]


def fmse_dists(ch, h=1):
    if h != 1:
        return None
    try:
        import torch
        m = _model()
        c = np.asarray(ch, dtype=np.float64)
        n = len(c); start = n - aa.TEST
        first = start - PIN
        if first < aa.CTX:
            return None
        pos = np.arange(first, n)
        ctx = torch.tensor(np.stack([c[t - aa.CTX:t] for t in pos]), dtype=torch.float32)
        q = np.asarray(aa.timestral_quantiles_from_contexts(ctx, h=1, size=SIZE, ckpt=CKPT), dtype=np.float64)   # (len(pos), 21)
        rows = []
        X = torch.tensor(np.stack([c[t - 2 * aa.CTX:t] for t in range(start, n)]))
        Q = torch.tensor(np.stack([q[t - PIN - first:t - first + 1] for t in range(start, n)]))
        with torch.no_grad():
            out = m(X, Q)["qX"].numpy()
        sp = float(os.environ.get("FM_Q_SPACING", "0.5"))
        return [aa.fixed_bandwidth_quantile_dist(aa.LEVELS21, np.sort(r), spacing_multiplier=sp) for r in out]
    except Exception as e:                                   # noqa: BLE001
        print(f"  fmse failed: {e}", flush=True)
        return None
