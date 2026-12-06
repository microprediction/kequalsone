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
