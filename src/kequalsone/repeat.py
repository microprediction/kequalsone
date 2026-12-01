"""Repeat handling for sticky series.

Some series repeat their previous value much of the time (rates held for weeks, rounded prices). A model that never outputs an exact
repeat pays heavily on those steps. The wrapper mixes the model's predictive with a point mass at "no change", weighted by the
recent share of exact repeats, with a narrow width tied to the typical non-zero move.
"""
from __future__ import annotations

import numpy as np

WINDOW = 64


def repeat_share(changes, window: int = WINDOW) -> float:
    """Share of exact repeats among the last ``window`` changes (0 for a series that never repeats)."""
    c = np.asarray(changes, dtype=float)[-window:]
    return float(np.mean(c == 0.0)) if len(c) else 0.0


def repeat_mixture(changes, window: int = WINDOW):
    """(pi, sigma): the weight of the point mass at no change and its width, from the history alone. pi is capped at 0.99.
    sigma is 1% of the median non-zero move (1e-9 if there is none)."""
    c = np.asarray(changes, dtype=float)[-window:]
    pi = min(repeat_share(c, window), 0.99)
    moves = np.abs(c[c != 0.0])
    sigma = 0.01 * float(np.median(moves)) if len(moves) else 1e-9
    return pi, max(sigma, 1e-9)
