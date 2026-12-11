"""Atom treatment in benchmarks/warp_train.py: atom intervals, overlap weights, and the atom-averaged log r."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import warp_train as W                                  # noqa: E402
from skaters.dist import Dist                           # noqa: E402


def test_atom_interval_finds_a_narrow_component_and_its_mass():
    D = Dist([(0.3, 0.0, 1e-9), (0.7, 0.0, 1.0)])
    a, b = W.atom_interval(D, 0.0, 1e-6)
    assert abs((b - a) - 0.3) < 1e-3
    assert W.atom_interval(D, 0.5, 1e-6) == (None, None)          # no atom away from the spike


def test_overlap_weights_rows_sum_to_one_and_split_across_bins():
    ov = W.overlap_weights(np.array([0.45, 0.10]), np.array([0.55, 0.12]), 10)
    assert np.allclose(ov.sum(1), 1.0)
    assert np.allclose(ov[0, 4:6], [0.5, 0.5]) and ov[1, 1] == 1.0


def test_atom_average_is_insensitive_to_the_bin_edge_and_zero_for_an_all_atom_forecast():
    import torch
    head = W.make_head(0, nbins=20)
    with torch.no_grad():
        head.bias[:] = torch.linspace(-2, 2, 20)
    x = torch.zeros(3, 0)
    u = torch.tensor([0.4999999, 0.5000001, 0.5])
    ua, ub = np.array([0.3, 0.3, 0.0]), np.array([0.7, 0.7, 1.0])
    ov = torch.from_numpy(W.overlap_weights(ua, ub, 20).astype(np.float32))
    with torch.no_grad():
        lr = head.log_r_atom(x, u, ov, torch.tensor([True, True, True])).numpy()
        pt = head.log_r(x, u).numpy()
    assert abs(lr[0] - lr[1]) < 1e-6                              # same side-independent value either side of 0.5
    assert abs(lr[2]) < 1e-5                                      # interval [0, 1]: P* = P, no gain
    assert abs(pt[0] - pt[1]) > 0.1                               # the point version jumps at the edge


def test_warpdist_scores_an_atom_by_its_probability_ratio():
    from warp_arm import WarpDist
    D = Dist([(0.4, 0.0, 1e-9), (0.6, 0.0, 1.0)])                 # atom at 0: CDF 0.3 -> 0.7 across it
    ident = WarpDist(D, np.full(20, 1 / 20), delta=1e-6)
    assert abs(ident.logpdf(0.0) - D.logpdf(0.0)) < 1e-9           # identity: no change at the atom
    w = np.full(20, 0.5 / 18); w[9] = w[10] = 0.25                  # all of [0.45, 0.55) gets weight 0.5
    d = WarpDist(D, w, delta=1e-6)
    a, b = W.atom_interval(D, 0.0, 1e-6)
    ov = W.overlap_weights(np.array([a]), np.array([b]), 20)[0]
    assert abs(d.logpdf(0.0) - (D.logpdf(0.0) + np.log(20 * np.dot(w, ov)))) < 1e-9
    pt = WarpDist(D, w)                                             # point convention: r at the PIT, bin 10
    assert abs(pt.logpdf(0.0) - (D.logpdf(0.0) + np.log(20 * 0.25))) < 1e-9


def _mixdist(pi=0.4, spike=0.3, w=None):
    import warp_arm as A
    D = Dist([(spike, 0.0, 1e-9), (1 - spike, 0.5, 1.0)])
    w = np.linspace(1, 2, 20) if w is None else w
    return A.MixDist(A.WarpDist(D, w / w.sum(), 1e-6), pi, 1e-6), D


def test_mixdist_puts_pi_at_zero_and_its_cdf_and_quantile_agree():
    md, _ = _mixdist()
    jump = md.cdf(0.0) - md.cdf(-1.0001e-6)                       # just below the window [-delta, delta]
    assert abs(jump - 0.4) < 1e-8                                  # the atom carries exactly pi
    assert md.cdf(-50) < 1e-6 and md.cdf(50) > 1 - 1e-6
    for p in (0.05, 0.3, 0.9):
        q = md.quantile(p)
        if q != 0.0:
            assert abs(md.cdf(q) - p) < 1e-4
    c0 = md.cdf(-1.0001e-6)
    assert md.quantile(c0 + 0.2) == 0.0                           # levels inside the jump map to the atom


def test_mixdist_log_increment_is_the_proper_one():
    import math
    md, D = _mixdist()
    lp0 = max(D.logpdf(0.0), -20.0)
    assert abs((md.logpdf(0.0) - lp0) - math.log(0.4 / md.PL)) < 1e-9
    y = 1.3; u = D.cdf(y)
    r = md.w.B * md.w.w[md.w._bin(u)]
    want = math.log((1 - 0.4) / (1 - md.PW)) + math.log(r)
    assert abs((md.logpdf(y) - max(D.logpdf(y), -20.0)) - want) < 1e-9


def test_mixdist_with_identity_weights_and_laplace_mass_is_laplace():
    md, D = _mixdist(pi=0.3, spike=0.3, w=np.ones(20))
    md2, _ = _mixdist(pi=md.PL, spike=0.3, w=np.ones(20))
    for y in (0.0, -1.0, 0.7, 2.5):
        assert abs(md2.logpdf(y) - max(D.logpdf(y), -20.0)) < 1e-6  # pi = laplace's own atom mass: no change
