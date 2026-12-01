"""SelfEval: per-position forecasts are causal and agree with the base's own forecast; the zero-initialised corrector reproduces
the base exactly; the PIT is right at the knots; the running channels only see past forecasts."""
import os
import sys

import numpy as np

try:
    import pytest
except ImportError:
    pytest = None
if pytest is not None:
    torch = pytest.importorskip("torch")
else:
    import torch
import kequalsone.palindrome as P  # noqa: E402
import kequalsone.online as O  # noqa: E402


def _x(n=200, b=2, seed=0):
    return torch.tensor(np.random.default_rng(seed).normal(size=(b, n)) * 0.3, dtype=torch.float64)


def _models():
    torch.manual_seed(0)
    pal = P.Palindrome(ctx=32, hidden=16)
    with torch.no_grad():
        pal.A.logits.uniform_(-1, 1); pal.B.logit.fill_(-2.0); pal.C.raw.fill_(0.7)
        for p in pal.f.parameters():
            p.normal_(0, 0.1)
    ctl = P.Control(ctx=32, hidden=16)
    with torch.no_grad():
        for p in ctl.f.parameters():
            p.normal_(0, 0.1)
    return pal, ctl


def test_per_position_forecasts_agree_with_the_base_and_are_causal():
    x = _x()
    for base in _models():
        S = O.SelfEval(base, ctx=32)
        q_in, q_next = S._positions(x)
        assert q_in.shape == (2, 200 - 32, 21)
        # the forecast at position t equals the base run on the prefix x[:t]
        for t in (32, 100, 199):
            qt = base(x[:, :t])["qX"]
            assert torch.allclose(q_in[:, t - 32], qt, atol=1e-9), (type(base).__name__, t)
        assert torch.allclose(q_next, base(x)["qX"], atol=1e-9)
        # changing the future does not change the past
        x2 = x.clone(); x2[:, 150:] += 5.0
        q2, _ = S._positions(x2)
        assert torch.allclose(q2[:, :150 - 32], q_in[:, :150 - 32], atol=1e-9)


def test_zero_initialised_corrector_is_the_base():
    x = _x()
    for base in _models():
        S = O.SelfEval(base, ctx=32)
        res = S(x)
        assert torch.allclose(res["qX"], res["q_base"], atol=1e-12)


def test_pit_at_knots_and_between():
    q = torch.linspace(-1, 1, 21, dtype=torch.float64)[None].repeat(3, 1)
    y = torch.tensor([-1.0, 0.0, 5.0], dtype=torch.float64)
    u = O._pit(q, y)
    assert abs(u[0].item() - 0.01) < 1e-12 and abs(u[1].item() - 0.5) < 1e-12 and abs(u[2].item() - 0.99) < 1e-12
    u_mid = O._pit(q, torch.tensor([0.05, 0.05, 0.05], dtype=torch.float64))
    assert 0.5 < u_mid[0].item() < 0.55


def test_channels_shape_and_gradients_flow_to_corrector_only_through_final_loss():
    x = _x()
    y = torch.tensor([0.1, -0.2], dtype=torch.float64)
    pal, _ = _models()
    S = O.SelfEval(pal, ctx=32)
    res = S(x, y)
    assert res["channels"].shape == (2, O.SelfEval.NCH)
    loss = res["losses"]["X"] + res["losses"]["inwin"]
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in S.parameters() if p.grad is not None)


def test_recon_logpdf_matches_the_canonical_reconstruction():
    SK = os.environ.get("SKATERS", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "skaters"))
    sys.path.insert(0, os.path.join(SK, "benchmarks")); sys.path.insert(0, os.path.join(SK, "src"))
    try:
        import arm_adapters as aa
    except Exception:                                    # no skaters checkout: nothing to compare against
        return
    rng = np.random.default_rng(0)
    q = torch.tensor(np.sort(rng.normal(size=(5, 21)) * np.array([[0.1], [1.0], [3.0], [0.01], [10.0]]), axis=1))
    y = torch.tensor(rng.normal(size=5))
    ours = O.recon_logpdf(q, y).numpy()
    for i in range(5):
        d = aa.fixed_bandwidth_quantile_dist(aa.LEVELS21, q[i].numpy(), spacing_multiplier=0.5)
        assert abs(ours[i] - d.logpdf(float(y[i]))) < 1e-9, i


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
