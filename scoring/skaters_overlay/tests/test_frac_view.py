"""arm_adapters.frac_view: the (1-B)^d view of the level built from the changes alone agrees with skaters' own
transform.fractional_difference applied to the levels, d=1 is the change itself and d=0 the running level."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "benchmarks"))
sys.path.insert(0, os.path.join(HERE, "src"))
import arm_adapters as aa  # noqa: E402
from skaters.transform import fractional_difference  # noqa: E402


def _series(n=60, seed=0):
    c = np.random.default_rng(seed).normal(size=n)
    return c, np.cumsum(c)


def test_d1_is_the_change_and_the_shift_is_zero():
    c, _ = _series()
    y, s = aa.frac_view(c, 1.0, 20)
    assert np.allclose(y, c) and np.allclose(s, 0.0)


def test_d0_is_the_running_level():
    c, lev = _series()
    y, _ = aa.frac_view(c, 0.0, len(c))
    assert np.allclose(y, lev)


def test_matches_skaters_fractional_difference_on_the_levels():
    c, lev = _series()
    n = len(c)
    for d in (0.25, 0.5, 0.75):
        fwd, _ = fractional_difference(d, n)
        state = None
        ref = []
        for v in lev:
            out, state = fwd(float(v), state)
            ref.append(out)
        y, _ = aa.frac_view(c, d, n)
        assert np.allclose(y, ref, atol=1e-9), d


def test_next_change_is_view_minus_known_shift():
    c, _ = _series()
    for d in (0.0, 0.5, 1.0):
        y, s = aa.frac_view(c, d, 30)
        assert np.allclose(y - s, c)
        y2, s2 = aa.frac_view(c[:-1], d, 30)           # the shift at the last index only needs earlier changes
        assert np.isclose(s2[-1] if len(s2) else 0.0, s[-2])
        assert np.isclose(s[-1], np.dot(aa.frac_weights(d, 30)[1:], c[::-1][1:30]) if len(c) > 30 else s[-1])
