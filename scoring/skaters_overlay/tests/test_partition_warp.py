"""partition_warp: the fitted density normalises, is the identity at zero shrinkage, is invariant to monotone feature maps,
recovers nothing on calibrated PITs and about the KL on miscalibrated ones, and finds conditional structure a plain histogram
cannot."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "benchmarks"))
import partition_warp as PW  # noqa: E402


def _calibrated(n=60000, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 3)).astype(np.float32), rng.uniform(size=n)


def test_bin_weights_normalise_and_zero_shrinkage_is_identity():
    X, u = _calibrated()
    T = PW.PartitionTree(min_leaf=500, max_leaves=40).fit(X, u)
    W = T.bin_weights(X[:200])
    assert np.allclose(W.sum(1), 1.0)
    assert np.allclose(T.log_r(X[:200], u[:200], lam=0.0), 0.0)


def test_calibrated_pits_give_no_held_out_gain():
    X, u = _calibrated()
    Xh, uh = _calibrated(seed=1)
    T = PW.PartitionTree(min_leaf=2000, max_leaves=40).fit(X, u)
    assert abs(T.log_r(Xh, uh).mean()) < 0.01


def test_unconditional_miscalibration_recovers_about_the_kl():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(80000, 2)).astype(np.float32)
    u = rng.beta(2.0, 2.0, size=80000)                      # too-wide intervals: PITs pile in the middle
    T = PW.PartitionTree(min_leaf=2000, max_leaves=60).fit(X, u)
    Xh = rng.normal(size=(40000, 2)).astype(np.float32); uh = rng.beta(2.0, 2.0, size=40000)
    gain = T.log_r(Xh, uh).mean()
    kl = 0.125                                               # KL(Beta(2,2) || Uniform) = log 6 - 2 * (psi(3) - psi(4))... = 0.1253
    assert 0.08 < gain < 0.15, gain


def test_conditional_tail_misspecification_is_found_only_with_features():
    rng = np.random.default_rng(3)
    n = 120000
    x = rng.normal(size=(n, 2)).astype(np.float32)
    # when x0 > 0 the forecaster is too narrow (PIT piles in the tails), when x0 <= 0 too wide; the marginal is nearly uniform
    hot = x[:, 0] > 0
    u = np.where(hot, rng.beta(0.6, 0.6, size=n), rng.beta(1.7, 1.7, size=n))
    T = PW.PartitionTree(min_leaf=3000, max_leaves=80).fit(x, u)
    H = PW.PartitionTree(min_leaf=3000, max_leaves=80).fit(np.zeros((n, 1), np.float32), u)   # no usable features
    xh = rng.normal(size=(40000, 2)).astype(np.float32); hh = xh[:, 0] > 0
    uh = np.where(hh, rng.beta(0.6, 0.6, size=40000), rng.beta(1.7, 1.7, size=40000))
    g_tree = T.log_r(xh, uh).mean(); g_hist = H.log_r(np.zeros((40000, 1), np.float32), uh).mean()
    assert g_tree > g_hist + 0.05, (g_tree, g_hist)
    assert any("feat" in nd for nd in T.nodes)             # it did split on a feature


def test_invariant_to_monotone_feature_transforms():
    X, u = _calibrated(seed=4)
    u = np.where(X[:, 0] > 0.5, u ** 2, u)                 # some conditional structure to find
    T1 = PW.PartitionTree(min_leaf=1000, max_leaves=30, seed=1).fit(X, u)
    T2 = PW.PartitionTree(min_leaf=1000, max_leaves=30, seed=1).fit(np.exp(X), u)
    assert np.allclose(T1.log_r(X[:500], u[:500]), T2.log_r(np.exp(X[:500]), u[:500]))


def test_forest_averages_and_normalises():
    X, u = _calibrated(seed=5)
    Fo = PW.PartitionForest(n_trees=3, min_leaf=1000, max_leaves=20).fit(X, u)
    W = Fo.bin_weights(X[:50])
    assert np.allclose(W.sum(1), 1.0) and W.shape == (50, 100)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
