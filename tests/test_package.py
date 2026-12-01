"""The package's pure parts (no model needed): the views agree with the definition, the one-step map back is exact, the repeat mixture
and the forecast distribution behave."""
import numpy as np

from kequalsone import NextForecast, frac_view, frac_weights, next_shift, repeat_mixture, repeat_share, to_change
from kequalsone.forecast import LEVELS21


def _changes(n=80, seed=0):
    return np.random.default_rng(seed).normal(size=n)


def test_d1_is_the_change_d0_the_level():
    c = _changes()
    y, s = frac_view(c, 1.0, 20)
    assert np.allclose(y, c) and np.allclose(s, 0.0)
    y0, _ = frac_view(c, 0.0, len(c))
    assert np.allclose(y0, np.cumsum(c))


def test_view_minus_shift_is_the_change_and_the_shift_is_causal():
    c = _changes()
    for d in (0.0, 0.5, 1.5):
        y, s = frac_view(c, d, 30)
        assert np.allclose(y - s, c)
        assert np.isclose(next_shift(c[:-1], d, 30), s[-1])


def test_weights_start_at_one():
    for d in (0.0, 0.3, 1.0, 1.7):
        assert frac_weights(d, 10)[0] == 1.0


def test_to_change_is_an_exact_shift_of_quantiles():
    q = np.linspace(-1, 1, 21)
    assert np.allclose(to_change(q, 0.25), q - 0.25)


def test_repeat_mixture():
    sticky = np.array([0.0] * 30 + [1.0, 2.0, 0.0, 1.0] * 4)
    pi, sigma = repeat_mixture(sticky)
    assert pi == repeat_share(sticky) > 0.5 and sigma > 0
    assert repeat_share(_changes()) == 0.0


def test_forecast_distribution_is_a_monotone_cdf_with_mixture():
    q = np.linspace(-2, 2, 21)
    plain = NextForecast(LEVELS21, q)
    assert plain.cdf(-10) == 0.0 and plain.cdf(10) == 1.0
    assert abs(plain.quantile(0.5) - 0.0) < 1e-6
    mix = NextForecast(LEVELS21, q, repeat_weight=0.4, repeat_sigma=1e-3)
    assert mix.cdf(1e-2) - mix.cdf(-1e-2) > 0.4 - 1e-6          # the point mass at no change
    xs = np.linspace(-3, 3, 200)
    cs = [mix.cdf(x) for x in xs]
    assert all(b >= a - 1e-12 for a, b in zip(cs, cs[1:]))
