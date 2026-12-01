"""chain_arm: every operator is affine at one step (the probe recovers (m, s)), a chain round-trips exactly, and with a stub model the
mapped-back quantiles are the stub's quantiles pushed through the inverses; Chain(diff) is the plain change view."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "benchmarks"))
sys.path.insert(0, os.path.join(HERE, "src"))
import chain_arm as C  # noqa: E402


def _levels(n=400, seed=0):
    return np.cumsum(np.random.default_rng(seed).normal(size=n)) + 50.0


def test_each_operator_round_trips_on_the_levels():
    lv = _levels()
    for nm in C.OPS:
        xs, ms, ss = C.run_chain(lv, [nm])
        ok = np.isfinite(ms[0]) & (ss[0] > 0) & np.isfinite(xs[1])
        assert ok.sum() > 300, nm
        assert np.allclose(ms[0][ok] + ss[0][ok] * xs[1][ok], lv[ok], rtol=1e-7, atol=1e-7), nm


def test_two_stage_chain_round_trips():
    lv = _levels()
    xs, ms, ss = C.run_chain(lv, ["diff", "std"])
    t = np.arange(200, 400)
    back = ms[1][t] + ss[1][t] * xs[2][t]
    assert np.allclose(back, xs[1][t])
    assert np.allclose(ms[0][t] + ss[0][t] * back, lv[t])


def test_chain_diff_with_identity_model_is_the_change_view():
    ch = np.random.default_rng(1).normal(size=300)
    seen = {}

    def stub(ctx):
        seen["ctx"] = ctx
        q = np.linspace(-1.0, 1.0, 21)
        return np.tile(q, (len(ctx), 1))

    rows = C.chain_quantile_rows(ch, ["diff"], stub, test=16)
    assert all(r is not None for r in rows)
    # the context of the last origin t = n - 1 is the CTX changes before it
    n = len(ch)
    assert np.allclose(seen["ctx"][-1], ch[n - 1 - C.aa.CTX:n - 1].astype(np.float32), atol=1e-5)
    # diff: next change = quantile of the transformed value (centre = last level, scale 1)
    assert np.allclose(rows[-1], np.linspace(-1.0, 1.0, 21), atol=1e-9)


def test_chain_names_have_no_back_to_back_repeats():
    names = C.chain_names(2)
    assert len(names) == len(C.OPS) + len(C.OPS) * (len(C.OPS) - 1)
    assert all(c[0] != c[1] for c in names if len(c) == 2)
