"""The palindrome's stages agree with skaters' reference transforms step by step, the inverses are exact (the transformed
target decodes back to the next change at every depth), the bank's leading coefficient is 1, and the quantiles stay monotone.
Needs torch and a skaters checkout (SKATERS env, default ../skaters); skipped otherwise. Runs as a script too."""
import os
import sys

import numpy as np

try:
    import pytest
except ImportError:                      # the torch environment may lack pytest; the file also runs as a script
    pytest = None
if pytest is not None:
    torch = pytest.importorskip("torch")
else:
    import torch
SK = os.environ.get("SKATERS", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "skaters"))
sys.path.insert(0, os.path.join(SK, "src"))
if pytest is not None:
    pytest.importorskip("skaters")
from skaters import transform as T  # noqa: E402

import kequalsone.palindrome as P  # noqa: E402


def _x(n=120, b=3, seed=0):
    return torch.tensor(np.random.default_rng(seed).normal(size=(b, n)).cumsum(axis=1) * 0.3 + 2.0, dtype=torch.float64)


def _ref(factory, row):
    fwd, _ = factory()
    st = None
    out = []
    for v in row:
        z, st = fwd(float(v), st)
        out.append(z)
    return np.array(out), st


def test_ema_residual_matches_reference():
    x = _x()
    for a in (0.05, 0.3):
        ours = P.ema_residual(x, a).numpy()
        for b in range(x.shape[0]):
            ref, _ = _ref(lambda: T.ema_transform(a), x[b].numpy())
            assert np.allclose(ours[b], ref, atol=1e-12)


def test_difference_and_fractional_difference_match_reference():
    x = _x()
    ours = P.difference(x).numpy()
    for b in range(x.shape[0]):
        ref, _ = _ref(T.difference, x[b].numpy())
        assert np.allclose(ours[b], ref, atol=1e-12)
    for d in (0.2, 0.4):
        ours = P.frac_difference(x, d, 30).numpy()
        for b in range(x.shape[0]):
            ref, _ = _ref(lambda: T.fractional_difference(d, 30), x[b].numpy())
            assert np.allclose(ours[b], ref, atol=1e-10)


def test_scale_stage_matches_reference_including_next_statistics():
    x = _x()
    S = P.ScaleStage(alpha=0.05)
    z, mu, sigma = S(x)
    for b in range(x.shape[0]):
        ref, st = _ref(lambda: T.standardize(0.05), x[b].numpy())
        assert np.allclose(z[b].detach().numpy(), ref, atol=1e-10)
        assert np.isclose(mu[b].item(), st["mu"]) and np.isclose(sigma[b].item(), np.sqrt(st["var"]))


def test_coord_stage_matches_reference_both_signs_and_inverts():
    y = torch.linspace(-5, 5, 101, dtype=torch.float64)
    for L in (0.5, 1.0, 1.5):
        C = P.CoordStage(L)
        fwd, _ = T.yeo_johnson(L)
        ref = np.array([fwd(float(v), None)[0] for v in y])
        assert np.allclose(C.g(y).detach().numpy(), ref, atol=1e-12)
        assert torch.allclose(C.g_inv(C.g(y)), y, atol=1e-9)


def test_bank_leading_coefficient_is_one_and_shift_is_causal():
    x = _x()
    A = P.FilterBank()
    with torch.no_grad():
        A.logits.copy_(torch.tensor([0.5, -1.0, 2.0, 0.0, 1.0, -0.5, 0.3], dtype=torch.float64))
    w0, shift = A.next_affine(x)
    assert torch.allclose(w0, torch.ones_like(w0), atol=1e-10)
    y = torch.tensor([0.7, -1.2, 0.1], dtype=torch.float64)
    full = A(torch.cat([x, y[:, None]], dim=1))[:, -1]
    assert torch.allclose(full, w0 * y + shift, atol=1e-10)


def test_targets_decode_exactly_to_the_next_change_at_every_depth():
    torch.manual_seed(0)
    x = _x()
    y = torch.tensor([0.7, -1.2, 0.1], dtype=torch.float64)
    for order in ("ABC", "CBA", "BAC"):
        M = P.Palindrome(ctx=64, hidden=16, order=order)
        with torch.no_grad():
            M.A.logits.uniform_(-2, 2); M.B.logit.fill_(-1.0); M.C.raw.fill_(0.6)
        enc = M.encode(x, y)
        inner = enc["t" + order[-1]]
        dec = M.decode(inner[:, None].expand(-1, 21), enc)
        for S in order:
            assert torch.allclose(dec["q" + S][:, 0], enc["t" + S], atol=1e-9), (order, S)
        assert torch.allclose(dec["qX"][:, 0], y, atol=1e-9), order


def test_cba_order_with_log_lambda_recovers_log_then_difference():
    """On a positive series, C at lambda -> 0 is log1p; with the difference gate fully open and the others shut, the inner
    sequence is the standardised log-difference (up to the standardize's running statistics)."""
    z = _x(seed=3)
    e = torch.exp(z / 4)
    M = P.Palindrome(ctx=32, hidden=8, order="CBA", lmbda=0.02)
    with torch.no_grad():
        M.A.logits.fill_(-30.0); M.A.logits[4] = 30.0                      # only "diff" open
    enc = M.encode(e)
    lg = torch.log1p(e)
    assert torch.allclose(enc["seq_C"], ((e + 1) ** 0.02 - 1) / 0.02, atol=1e-12)
    assert torch.allclose(enc["seq_C"], lg, atol=0.06)                        # lambda 0.02 is close to the log
    d = enc["seq_A"][:, 2:]
    ref = P.difference(enc["seq_B"])[:, 2:]
    assert torch.allclose(d, ref, atol=1e-9)


def test_forward_gives_monotone_quantiles_and_finite_losses_with_gradients():
    torch.manual_seed(0)
    x = _x()
    y = torch.tensor([0.7, -1.2, 0.1], dtype=torch.float64)
    for M in (P.Palindrome(ctx=64, hidden=16), P.Control(ctx=64, hidden=16)):
        res = M(x, y)
        assert (res["qX"][:, 1:] >= res["qX"][:, :-1]).all()
        loss = sum(res["losses"].values())
        assert torch.isfinite(loss)
        loss.backward()
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in M.parameters())


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
