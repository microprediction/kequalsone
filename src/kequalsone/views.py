"""Fractional-difference views of a series, built from its changes alone.

A series L with changes D = (1-B)L can be shown to a model through the view (1-B)^d L = (1-B)^(d-1) D:
d = 0 is the level, d = 1 the change itself, 0 < d < 1 a fractional cumulative sum of the changes, d > 1 an over-difference.

The view's next value is y'_t = D_t + s_t, where s_t is a weighted sum of PAST changes and so is known at the origin. The next
change is therefore y'_t - s_t: an exact shift, and quantiles commute with shifts, so a model's quantiles for the view map
back to quantiles of the next change by subtracting s_t. This is exact at one step ahead and only approximate afterwards.
"""
from __future__ import annotations

import numpy as np

DEFAULT_WINDOW = 64


def frac_weights(d: float, window: int | None = None) -> np.ndarray:
    """Weights pi_j of the fractional cumulative sum applied to the changes: pi_0 = 1, pi_j = pi_{j-1} (j - 1 + a) / j with
    a = 1 - d. d = 1 gives (1, 0, 0, ...); d = 0 gives all ones."""
    n = DEFAULT_WINDOW if window is None else int(window)
    a = 1.0 - float(d)
    w = np.empty(n)
    w[0] = 1.0
    for j in range(1, n):
        w[j] = w[j - 1] * (j - 1 + a) / j
    return w


def frac_view(changes, d: float, window: int | None = None):
    """The (1-B)^d view of the series, from its changes. Returns (view, shift): view[t] = changes[t] + shift[t] where
    shift[t] depends only on changes before t, so the next change is view - shift."""
    c = np.asarray(changes, dtype=float)
    n = len(c)
    w = frac_weights(d, window)
    m = len(w)
    shift = np.zeros(n)
    for t in range(n):
        k = min(t, m - 1)
        if k > 0:
            shift[t] = np.dot(w[1:k + 1], c[t - 1::-1][:k])
    return c + shift, shift


def to_change(view_quantiles, shift_next: float):
    """Map a model's quantiles for the next view value to quantiles of the next change (exact at one step)."""
    return np.asarray(view_quantiles, dtype=float) - float(shift_next)


def next_shift(changes, d: float, window: int | None = None) -> float:
    """The known shift for the NEXT view value, given all changes so far."""
    c = np.asarray(changes, dtype=float)
    w = frac_weights(d, window)
    k = min(len(c), len(w) - 1)
    return float(np.dot(w[1:k + 1], c[::-1][:k])) if k > 0 else 0.0
