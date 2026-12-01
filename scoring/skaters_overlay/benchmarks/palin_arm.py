"""Canonical arm for the palindrome (kequalsone.palindrome) and its control: one-step quantiles of the next change from the
trained network, through the same q21 reconstruction as Timestral.

    Palin(q21)      PAL_HEAD   = .../runs/palin/<tag>/palin.pt
    PalinCtl(q21)   PAL_CTL    = .../runs/palin/<tag>/control.pt

kequalsone/src must be on PYTHONPATH (or set KEQUALSONE to the repo). PAL_WARM / PAL_CTX / PAL_HIDDEN as trained.
"""
from __future__ import annotations
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
KQ = os.environ.get("KEQUALSONE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "kequalsone"))
sys.path.insert(0, os.path.join(KQ, "src"))
import arm_adapters as aa  # noqa: E402

WARM, CTX = int(os.environ.get("PAL_WARM", 128)), int(os.environ.get("PAL_CTX", 128))
HIDDEN = int(os.environ.get("PAL_HIDDEN", 256))
_models = {}


def _load(kind):
    import torch
    import kequalsone.palindrome as P
    path = os.environ["PAL_HEAD" if kind == "palin" else "PAL_CTL"]
    if path not in _models:
        m = P.Palindrome(CTX, HIDDEN) if kind == "palin" else P.Control(CTX, HIDDEN)
        if os.environ.get("PAL_MODEL", "palin") == "online":     # heads trained inside the self-evaluation wrapper
            from kequalsone.online import SelfEval
            m = SelfEval(m, CTX)
        m.load_state_dict(torch.load(path, map_location="cpu"))
        m.eval()
        _models[path] = m
    return _models[path]


def palin_dists(ch, h=1, kind="palin"):
    if h != 1:
        return None
    try:
        import torch
        m = _load(kind)
        c = np.asarray(ch, dtype=np.float64)
        n = len(c); L = WARM + CTX
        if n < L + aa.TEST:
            return None
        origins = range(n - aa.TEST, n)
        X = torch.tensor(np.stack([c[t - L:t] for t in origins]))
        with torch.no_grad():
            q = m(X)["qX"].numpy()
        sp = float(os.environ.get("FM_Q_SPACING", "0.5"))
        return [aa.fixed_bandwidth_quantile_dist(aa.LEVELS21, np.sort(row), spacing_multiplier=sp) for row in q]
    except Exception as e:                                   # noqa: BLE001
        print(f"  palin failed: {e}", flush=True)
        return None
