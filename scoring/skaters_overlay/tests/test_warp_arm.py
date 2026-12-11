"""WarpDist (benchmarks/warp_arm.py): a re-weighting of laplace's density in its own probability coordinates."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from skaters.dist import Dist                       # noqa: E402
from warp_arm import WarpDist                       # noqa: E402

BASE = Dist([(0.7, 0.0, 1.0), (0.3, 0.5, 2.5)])


def test_identity_weights_reproduce_the_base():
    d = WarpDist(BASE, np.full(20, 1 / 20))
    for y in (-3.0, -0.4, 0.0, 0.7, 4.0):
        assert abs(d.logpdf(y) - BASE.logpdf(y)) < 1e-6
        assert abs(d.cdf(y) - BASE.cdf(y)) < 1e-6
        assert abs(d.crps(y) - BASE.crps(y)) < 0.02 * BASE.crps(y) + 1e-3     # 100-level quantile approximation
    for p in (0.05, 0.5, 0.95):
        assert abs(d.quantile(p) - BASE.quantile(p)) < 1e-5
    assert abs(d.mean - BASE.mean) < 0.05 and abs(d.std - BASE.std) < 0.1


def test_warped_density_is_a_density_and_cdf_inverts_quantile():
    w = np.array([0.02, 0.03, 0.05, 0.1, 0.1, 0.2, 0.2, 0.1, 0.1, 0.1])
    d = WarpDist(BASE, w)
    xs = np.linspace(-12, 14, 4001)
    dens = np.array([math.exp(d.logpdf(float(x))) for x in xs])
    assert abs(np.trapezoid(dens, xs) - 1.0) < 2e-3
    for p in (0.01, 0.2, 0.5, 0.77, 0.99):
        assert abs(d.cdf(d.quantile(p)) - p) < 1e-6
    y = 0.3                                              # log p = log p_laplace + log(B * w[bin(F(y))])
    k = min(int(BASE.cdf(y) * 10), 9)
    assert abs(d.logpdf(y) - (BASE.logpdf(y) + math.log(10 * w[k]))) < 1e-9


def test_bin_uses_the_float32_pit_the_heads_were_fit_on():
    # a symmetric laplace atom gives u = 0.49999999999999994 (float64); the tapes stored float32 (0.5), so the
    # heads learned the atom in bin B/2. Scoring must look it up there too, not in the near-empty bin below.
    w = np.full(20, 0.01); w[10] = 1 - 0.19
    d = WarpDist(BASE, w)
    assert d._bin(0.49999999999999994) == 10
    assert d._bin(0.5) == 10 and d._bin(0.0) == 0 and d._bin(1.0) == 19


def test_feature_cache_does_not_collide_on_sticky_series():
    # two different series with the same length, first value, last value and sum: the old cache key
    # (len, ch[0], ch[-1], sum) returned the first series' laplace predictives for the second
    import warp_arm
    a = [0.0] * 30 + [1.0, -1.0] + [0.0] * 120
    b = [0.0] * 60 + [2.0, -2.0] + [0.0] * 90
    assert len(a) == len(b) and sum(a) == sum(b) and a[0] == b[0] and a[-1] == b[-1]
    warp_arm._last.clear()
    da, _ = warp_arm._features(a, "R1")
    ya = [d.logpdf(0.0) for d in da]
    db, _ = warp_arm._features(b, "R1")
    yb = [d.logpdf(0.0) for d in db]
    warp_arm._last.clear()
    db2, _ = warp_arm._features(b, "R1")
    assert [d.logpdf(0.0) for d in db2] == yb                 # b scored after a == b scored fresh
    assert ya != yb


def test_pool_dist_is_the_exact_mixture():
    from arm_adapters import PoolDist
    A, B = Dist([(1.0, 0.0, 1.0)]), Dist([(0.7, 0.0, 0.3), (0.3, 1.5, 2.0)])
    w = [0.25, 0.75]
    P = PoolDist([A, B], w)
    for y in (-2.0, 0.0, 0.4, 3.0):
        assert abs(math.exp(P.logpdf(y)) - (0.25 * math.exp(A.logpdf(y)) + 0.75 * math.exp(B.logpdf(y)))) < 1e-9
        assert abs(P.cdf(y) - (0.25 * A.cdf(y) + 0.75 * B.cdf(y))) < 1e-9
    for p in (0.05, 0.5, 0.95):
        assert abs(P.cdf(P.quantile(p)) - p) < 1e-6
    ref = Dist.combine([A, B], w)
    assert abs(P.mean - ref.mean) < 1e-9 and abs(P.std - ref.std) < 1e-6
    assert abs(P.crps(0.3) - ref.crps(0.3)) < 0.03 * ref.crps(0.3) + 1e-3
