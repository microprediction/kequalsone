"""kequalsone: forecasting the next data point (horizon k = 1).

views     fractional-difference views of a series, built from its changes, and the exact one-step map back
repeat    the repeat mixture for sticky series
forecast  quantiles of the next change from a Timestral-family model (optional dependency)
"""
from .forecast import NextForecast, forecast_next, model_quantiles
from .repeat import repeat_mixture, repeat_share
from .views import frac_view, frac_weights, next_shift, to_change

__version__ = "0.1.0"
__all__ = ["NextForecast", "forecast_next", "model_quantiles", "repeat_mixture", "repeat_share",
           "frac_view", "frac_weights", "next_shift", "to_change"]
