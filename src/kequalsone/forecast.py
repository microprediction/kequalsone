"""Forecast the next data point of a series from its history.

    from kequalsone import forecast_next
    fc = forecast_next(changes, "path/to/checkpoint-or-hf-id")     # needs the [model] extra (timestral, torch)
    fc.quantiles                                                    # 21 quantiles of the NEXT CHANGE at fc.levels
    fc.quantile(0.5), fc.cdf(0.0)                                   # including the repeat mixture, if any

The model is shown the (1-B)^d view of the last ``ctx`` values (d = 1, the changes, by default: models score best there) and its
quantiles are shifted back to the next change. The optional repeat mixture adds a point mass at "no change" for sticky series.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .repeat import repeat_mixture
from .views import frac_view, next_shift, to_change

LEVELS21 = np.array([0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
                     0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99])
BASE_MODEL = "mistralai/Timestral-28M"

_models: dict = {}


def _load(source: str | None, device: str):
    from timestral import TimestralForecaster                    # optional dependency
    key = (source, device)
    if key not in _models:
        _models[key] = TimestralForecaster.from_pretrained(source or BASE_MODEL, device=device)
    return _models[key]


def model_quantiles(contexts, source: str | None = None, device: str = "cpu") -> np.ndarray:
    """(n, 21) one-step quantiles of the model for each row of ``contexts`` (n, ctx), with the options that would distort
    changes switched off (symmetric averaging and the nonnegativity clip)."""
    x = np.asarray(contexts, dtype=np.float32)
    if x.ndim != 2 or not np.all(np.isfinite(x)):
        raise ValueError("contexts must be a finite two-dimensional array")
    fc = _load(source, device).forecast(x[:, None, :], prediction_length=1, symmetric_averaging=False, clip_nonnegative=False)
    q = np.asarray(fc.quantiles, dtype=float)[:, 0, 0, :]
    if q.shape[1] != len(LEVELS21) or np.any(np.diff(q, axis=1) < 0):
        raise ValueError("unexpected model quantiles")
    return q


@dataclass
class NextForecast:
    levels: np.ndarray
    quantiles: np.ndarray                          # of the next change, at ``levels``
    repeat_weight: float = 0.0                     # weight of the point mass at no change
    repeat_sigma: float = 1e-9
    d: float = 1.0
    _knots: tuple = field(default=None, repr=False)

    def _model_cdf(self, x: float) -> float:
        q, p = self.quantiles, self.levels
        if x <= q[0]:
            return 0.0 if x < q[0] else float(p[0])
        if x >= q[-1]:
            return 1.0 if x > q[-1] else float(p[-1])
        return float(np.interp(x, q, p))            # piecewise linear in the quantiles; flat tails beyond the 1% and 99% levels

    def cdf(self, x: float) -> float:
        base = self._model_cdf(x)
        if self.repeat_weight <= 0.0:
            return base
        point = 0.5 * (1.0 + math.erf(x / (self.repeat_sigma * math.sqrt(2.0))))
        return (1.0 - self.repeat_weight) * base + self.repeat_weight * point

    def quantile(self, p: float) -> float:
        lo, hi = float(self.quantiles[0]), float(self.quantiles[-1])
        span = max(hi - lo, 1e-12)
        lo, hi = lo - span, hi + span
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if self.cdf(mid) < p else (lo, mid)
        return 0.5 * (lo + hi)


def forecast_next(changes, source: str | None = None, d: float = 1.0, ctx: int = 128, repeat: bool = True,
                  device: str = "cpu") -> NextForecast:
    """Quantiles of the next change of a series, given its past changes (oldest first)."""
    c = np.asarray(changes, dtype=float)
    if len(c) < 8 or not np.all(np.isfinite(c)):
        raise ValueError("need at least 8 finite changes")
    view, _ = frac_view(c, d)
    context = view[-ctx:]
    if len(context) < ctx:
        context = np.concatenate([np.full(ctx - len(context), np.nan), context])
    if np.isnan(context).any():
        raise ValueError(f"need at least {ctx} changes for a {ctx}-value context")
    q = model_quantiles(context[None, :], source, device)[0]
    qc = to_change(q, next_shift(c, d))
    pi, sigma = repeat_mixture(c) if repeat else (0.0, 1e-9)
    return NextForecast(LEVELS21, qc, pi, sigma, d)
