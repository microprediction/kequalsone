"""manager_arm: the portfolio manager's features and head are defined for any number of experts K, and K = 3 is unchanged."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks"))
import manager_arm as M  # noqa: E402


def test_feat_dim_matches_the_three_expert_layout():
    assert M.feat_dim(3) == M.NF == 12
    assert M.feat_dim(2) == 9 and M.feat_dim(5) == 18


def test_step_feats_has_the_right_length_for_any_k():
    hist = list(np.sin(np.arange(64) / 3.0))
    for k in (2, 3, 5):
        x = M.step_feats(hist, [0.0] + [0.1 * j for j in range(1, k)], [1.0] * k, [0.0] * (k - 1))
        assert x.shape == (M.feat_dim(k),) and np.all(np.isfinite(x))


def test_update_ew_moves_toward_the_score_gap_against_expert_zero():
    ew = M.update_ew([0.0, 0.0, 0.0], [0.0, 1.0, -1.0, 2.0])
    assert len(ew) == 3
    assert ew[0] > 0 > ew[1] and ew[2] > ew[0]
    assert np.allclose(ew, [0.1, -0.1, 0.2])        # (1 - EW_DECAY) * clipped gap


def test_zero_head_gives_the_equal_weight_pool_for_any_k():
    for k in (2, 3, 4):
        nf = M.feat_dim(k)
        h = M.Head(np.zeros((nf, 4)), np.zeros(4), np.zeros((4, k)), np.zeros(k), np.zeros(nf), np.ones(nf))
        w = h.weights(np.random.default_rng(0).normal(size=nf))
        assert h.k == k and np.allclose(w, 1.0 / k) and abs(w.sum() - 1.0) < 1e-12


def test_weights_respect_the_floor_and_sum_to_one():
    nf, k = M.feat_dim(3), 3
    rng = np.random.default_rng(1)
    h = M.Head(rng.normal(size=(nf, 4)), np.zeros(4), 50 * rng.normal(size=(4, k)), np.zeros(k), np.zeros(nf), np.ones(nf))
    w = h.weights(rng.normal(size=nf))
    assert w.min() >= M.EPS_W - 1e-12 and abs(w.sum() - 1.0) < 1e-12
