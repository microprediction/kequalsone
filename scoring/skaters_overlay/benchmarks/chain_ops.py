"""The operators of the chain arms (no model, no arm_adapters import so the registry can list chains cheaply).

Chains of skaters transforms around a foundation model: A - B - C - [model] - C^-1 - B^-1 - A^-1, scored one step ahead.

Each reference transform in skaters.transform is, at one step, affine in the new observation: z_t = (x_t - m_t) / s_t, where the
centre m_t and the scale s_t depend only on the past of x. We read (m_t, s_t) off the reference ``forward`` itself by probing it
at two values of x_t from copies of the same state, so nothing is re-implemented and every operator in the library that is affine at
one step can be used. A chain feeds the model the last transformed series and maps its quantiles back stage by stage,
q_x = m + s * q_z, which is exact at h = 1 and commutes with quantiles (s > 0). The series entering the chain is the LEVEL (the
cumulative sum of the changes), so ``difference`` recovers the changes and Chain(difference) is the same input as the plain arm.

    Chain(a>b>c)(q21)   with operators named in OPS, e.g. Chain(diff)(q21), Chain(frac0.5>std)(q21)

Env: CHAIN_SIZE (28M), CHAIN_CKPT (a fine-tuned checkpoint instead of the released model), CHAIN_SEASON (period for sdiff, 52).
"""
from __future__ import annotations
import copy
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skaters import transform as T  # noqa: E402

SIZE = os.environ.get("CHAIN_SIZE", "28M")
CKPT = os.environ.get("CHAIN_CKPT") or None
SEASON = int(os.environ.get("CHAIN_SEASON", "52"))

OPS = {
    "diff":     lambda: T.difference(),
    "frac0.5":  lambda: T.fractional_difference(0.5, 64),
    "std":      lambda: T.standardize(0.05),
    "ema":      lambda: T.ema_transform(0.05),
    "drift":    lambda: T.drift(),
    "holt":     lambda: T.holt_linear(),
    "theta":    lambda: T.theta(),
    "ou":       lambda: T.ou_transform(),
    "sdiff":    lambda: T.seasonal_difference(SEASON),
    "garch":    lambda: T.garch(),
}


def _affine(fwd, state, x):
    """(m, s, z): the reference forward at x_t from ``state`` is z = (x - m) / s. Two probes, the second sized to the first's slope,
    so that the difference of the outputs is O(1) whatever the scale of x. Returns (nan, nan, z) while the transform is cold."""
    z1, _ = fwd(x, copy.deepcopy(state))
    dx = 1.0
    z2, _ = fwd(x + dx, copy.deepcopy(state))
    if not (np.isfinite(z1) and np.isfinite(z2)) or z2 == z1:
        return float("nan"), float("nan"), z1
    s = dx / (z2 - z1)
    dx = abs(s) if abs(s) > 0 else 1.0
    z2, _ = fwd(x + dx, copy.deepcopy(state))
    if z2 == z1:
        return float("nan"), float("nan"), z1
    s = dx / (z2 - z1)
    return x - s * z1, s, z1


def run_chain(levels, names):
    """Forward pass of the chain over the whole level series. Returns xs (list of L+1 arrays, xs[0] the levels, xs[k] after k stages)
    and (ms, ss): the centre and scale of stage k at every index, nan where undefined (cold start or a degenerate scale)."""
    n = len(levels)
    fw = [OPS[nm]()[0] for nm in names]
    states = [None] * len(names)
    xs = [np.asarray(levels, float)] + [np.full(n, np.nan) for _ in names]
    ms = [np.full(n, np.nan) for _ in names]
    ss = [np.full(n, np.nan) for _ in names]
    for t in range(n):
        x = float(xs[0][t])
        for k, f in enumerate(fw):
            if states[k] is not None and np.isfinite(x):
                ms[k][t], ss[k][t], _ = _affine(f, states[k], x)
            z, states[k] = f(x, states[k])
            if states[k] is None or not np.isfinite(z):
                x = float("nan")
            else:
                x = z
            xs[k + 1][t] = x
    for k in range(len(names)):                              # a stage whose scale is not positive cannot be inverted
        bad = ~(ss[k] > 0)
        ms[k][bad] = np.nan
        ss[k][bad] = np.nan
    return xs, ms, ss


def chain_names(depth=2):
    """All chains over OPS with no stage repeated back to back, up to ``depth`` stages."""
    out, layer = [], [[]]
    for _ in range(depth):
        layer = [c + [o] for c in layer for o in OPS if not c or c[-1] != o]
        out += layer
    return out


def spec(names):
    return "Chain(" + ">".join(names) + ")(q21)"
