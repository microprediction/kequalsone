"""Pre-training smoke tests: is the plumbing right *before* any weight moves?

    SKATERS=~/github/skaters  $SKATERS/.venv-timestral/bin/python test_smoke.py

Each check prints PASS/FAIL with the number behind it. Nothing here needs the corpus.
"""
from __future__ import annotations
import os, sys, math, tempfile, traceback
os.environ.setdefault("TS_SYNTH", "1")
os.environ.setdefault("TS_DEVICE", "mps")
import numpy as np, torch
import finetune as F

RESULTS = []
def check(name):
    def deco(fn):
        try:
            msg = fn()
            RESULTS.append((name, True, msg or ""))
        except Exception as e:                                   # noqa: BLE001
            RESULTS.append((name, False, f"{type(e).__name__}: {e}"))
            traceback.print_exc(limit=2)
        r = RESULTS[-1]
        print(f"{'PASS' if r[1] else 'FAIL'}  {r[0]}  {r[2]}", flush=True)
        return fn
    return deco

REV = F.REVISIONS[F.SIZE]
model = F.build()                                   # CPU copy
def series(seed=0, n=400, scale=3.0):
    r = np.random.default_rng(seed)
    return (r.standard_t(4, n) * scale).astype(np.float32)

def batch_from(a, origins, ctx=F.CTX):
    X = np.zeros((len(origins), ctx), np.float32); M = np.zeros_like(X, dtype=bool)
    S = np.zeros(len(origins), np.float32); Y = np.zeros(len(origins), np.float32)
    for j, t in enumerate(origins):
        c = a[max(0, t - ctx):t]; s = float(c.std())
        X[j, ctx - len(c):] = c / s; M[j, ctx - len(c):] = True; S[j] = s; Y[j] = a[t] / s
    return X, M, S, Y


@check("1 my forward path reproduces the official forecaster (full context)")
def _():
    from timestral import TimestralForecaster
    a = series(); origins = list(range(300, 332))
    X, M, S, _y = batch_from(a, origins)
    with torch.no_grad():
        q = model.eval().predict_block(torch.from_numpy(X), torch.from_numpy(M),
                                       torch.arange(len(origins)), 1)[:, 0, :].numpy() * S[:, None]
    fc = TimestralForecaster(model.eval())
    ctxs = np.stack([a[t - F.CTX:t] for t in origins])
    ref = np.asarray(fc.forecast(ctxs[:, None, :], prediction_length=1, symmetric_averaging=False,
                                 clip_nonnegative=False).quantiles)[:, 0, 0, :]
    err = float(np.abs(q - ref).max() / np.abs(ref).max())
    assert err < 1e-4, f"relative max error {err:.2e}"
    return f"max relative diff {err:.1e}"


@check("2 same, with a short context (left-padded, masked) as at the start of a series")
def _():
    from timestral import TimestralForecaster
    a = series(1); origins = [40, 64, 90]
    X, M, S, _y = batch_from(a, origins)
    with torch.no_grad():
        q = model.eval().predict_block(torch.from_numpy(X), torch.from_numpy(M),
                                       torch.arange(3), 1)[:, 0, :].numpy() * S[:, None]
    fc = TimestralForecaster(model.eval()); worst = 0.0
    for j, t in enumerate(origins):
        ref = np.asarray(fc.forecast(a[None, None, :t], prediction_length=1, symmetric_averaging=False,
                                     clip_nonnegative=False).quantiles)[0, 0, 0, :]
        worst = max(worst, float(np.abs(q[j] - ref).max() / np.abs(ref).max()))
    assert worst < 0.05, f"relative max error {worst:.2e}"
    return f"max relative diff {worst:.1e} (padding conventions differ slightly if > 1e-4)"


@check("3 MPS forward agrees with CPU")
def _():
    a = series(2); X, M, S, _y = batch_from(a, list(range(300, 332)))
    m_dev = F.build().to(F.DEVICE).eval()
    with torch.no_grad():
        qd = F.forward_q(m_dev, X, M).cpu().numpy()
        qc = model.eval().predict_block(torch.from_numpy(X), torch.from_numpy(M),
                                        torch.arange(32), 1)[:, 0, :].numpy()
    err = float(np.abs(qd - qc).max() / np.abs(qc).max())
    assert err < 1e-3, f"relative max error {err:.2e}"
    return f"device {F.DEVICE}, max relative diff {err:.1e}"


@check("4 quantiles are non-crossing and finite")
def _():
    a = series(3); X, M, S, _y = batch_from(a, list(range(200, 264)))
    with torch.no_grad():
        q = F.forward_q(F.build().to(F.DEVICE).eval(), X, M).cpu().numpy()
    assert np.isfinite(q).all() and (np.diff(q, axis=1) >= 0).all()
    return f"{q.shape}"


@check("5 forecasts are scale equivariant (x -> c*x scales quantiles by c)")
def _():
    from timestral import TimestralForecaster
    a = series(4); ctx = a[None, None, 200:328]
    fc = TimestralForecaster(model.eval()); kw = dict(prediction_length=1, symmetric_averaging=False, clip_nonnegative=False)
    q1 = np.asarray(fc.forecast(ctx, **kw).quantiles)[0, 0, 0]
    q2 = np.asarray(fc.forecast(ctx * 1000.0, **kw).quantiles)[0, 0, 0]
    err = float(np.abs(q2 / 1000.0 - q1).max() / np.abs(q1).max())
    assert err < 1e-3, f"{err:.2e}"
    return f"relative diff {err:.1e} (so dividing by the context std in training is harmless)"


@check("6 pinball loss matches a numpy reference")
def _():
    r = np.random.default_rng(0); q = np.sort(r.standard_normal((16, 21)), axis=1).astype(np.float32)
    y = r.standard_normal(16).astype(np.float32); lv = np.array(model.config.quantile_knots, np.float32)
    e = y[:, None] - q; ref = np.maximum(lv * e, (lv - 1) * e).mean()
    got = float(F.pinball(torch.from_numpy(q), torch.from_numpy(y), torch.from_numpy(lv)))
    assert abs(got - ref) < 1e-6, (got, ref)
    return f"{got:.6f}"


@check("7 the batch sampler never puts the target (or anything after it) in the context")
def _():
    a = np.arange(1, 501, dtype=np.float32)               # consecutive integers: any leak is visible
    rng = np.random.default_rng(0); n = 0
    for _ in range(100):
        X, M, Y, _S = F.make_batch([("S", a)], rng, 16)
        for j in range(16):
            c = X[j][M[j]]
            step = c[-1] - c[-2]                           # one raw unit, in scaled units
            assert abs((Y[j] - c[-1]) - step) < 1e-4 * max(1.0, abs(step)), "target is not exactly one step past the context"
            assert (np.diff(c) > 0).all() and not M[j][: F.CTX - len(c)].any()
            n += 1
    return f"{n} samples: target = last context + 1 step, padding masked"


@check("8 only the intended parameters get gradients, and the frozen copy never changes")
def _():
    m = F.build(); F.TRAIN = "last"; ps = F.choose_trainable(m); m.to(F.DEVICE).train()
    frozen = F.build().to(F.DEVICE).eval()
    snap = {k: v.detach().clone() for k, v in frozen.state_dict().items()}
    a = series(5); X, M, S, Y = batch_from(a, list(range(100, 164)))
    q = F.forward_q(m, X, M); loss = F.pinball(q, torch.from_numpy(Y).to(F.DEVICE),
                                               torch.tensor(m.config.quantile_knots, device=F.DEVICE))
    loss.backward()
    got = {n for n, p in m.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
    train_names = {n for n, p in m.named_parameters() if p.requires_grad}
    assert got <= train_names and len(got) > 0.9 * len(train_names), (len(got), len(train_names))
    assert all(p.grad is None for n, p in m.named_parameters() if not p.requires_grad)
    torch.optim.AdamW(ps, lr=1e-3).step()
    assert all(torch.equal(v, frozen.state_dict()[k]) for k, v in snap.items())
    return f"{len(got)}/{len(train_names)} trainable tensors received gradient; frozen copy bit-identical"


@check("9 save -> reload gives bit-identical forecasts")
def _():
    from timestral import TimestralForecaster
    m = F.build(); F.TRAIN = "head"; ps = F.choose_trainable(m)
    with torch.no_grad():
        for p in ps: p.add_(0.01 * torch.randn_like(p))                 # make it differ from the release
    with tempfile.TemporaryDirectory() as d:
        F.save(m, d); fc2 = TimestralForecaster.from_pretrained(d, device="cpu")
    fc1 = TimestralForecaster(m.eval()); a = series(6)[None, None, 100:228]
    kw = dict(prediction_length=1, symmetric_averaging=False, clip_nonnegative=False)
    q1 = np.asarray(fc1.forecast(a, **kw).quantiles); q2 = np.asarray(fc2.forecast(a, **kw).quantiles)
    assert np.array_equal(q1, q2), float(np.abs(q1 - q2).max())
    return "exact"


@check("10 evaluate() log score equals the harness's timestral_dists + score_steps (zero-shot)")
def _():
    import foundation_study as Z, arm_adapters as AA
    a = series(7, n=300).astype(float)
    ch = a.tolist(); T = Z.TEST
    dists = AA.timestral_dists(ch, 1, "28M", "q21")
    ref_lp, _crps = Z.score_steps(dists, ch[-T:])
    F.EVAL_SERIES = 1
    r = F.evaluate(model.to(F.DEVICE), F.build().to(F.DEVICE).eval(), [("S", a.astype(np.float32))],
                   torch.tensor(model.config.quantile_knots, device=F.DEVICE))
    got = r["zero-shot"][1]
    assert abs(got - ref_lp) < 5e-3, (got, ref_lp)
    return f"mine {got:+.5f} vs harness {ref_lp:+.5f}"


@check("11 the family split is deterministic and keeps families whole")
def _():
    import learned_split as L, fred_universe as fu
    ids = ["DGS10", "DGS5", "DGS2", "DGS1", "DEXUSEU", "DEXJPUS", "DEXCAUS", "MORTGAGE30US", "WGS10YR", "WGS5YR"]
    sides = {i: L.split_of(i) for i in ids}
    assert sides == {i: L.split_of(i) for i in ids}
    fam = {}
    for i in ids: fam.setdefault(fu.family(i), set()).add(sides[i])
    assert all(len(v) == 1 for v in fam.values()), fam
    return f"{len(fam)} families, none split across sides"


@check("12 one batch can be overfit (the optimiser, loss and gradients actually learn)")
def _():
    m = F.build(); F.TRAIN = "last"; ps = F.choose_trainable(m); m.to(F.DEVICE).train()
    a = series(8); X, M, S, Y = batch_from(a, list(range(100, 164)))
    y = torch.from_numpy(Y).to(F.DEVICE); lv = torch.tensor(m.config.quantile_knots, device=F.DEVICE)
    opt = torch.optim.AdamW(ps, lr=1e-4); first = None
    for i in range(60):
        loss = F.pinball(F.forward_q(m, X, M), y, lv); opt.zero_grad(); loss.backward(); opt.step()
        first = float(loss) if first is None else first
    last = float(loss)
    assert last < 0.8 * first, (first, last)
    return f"pinball {first:.4f} -> {last:.4f} on 64 fixed examples in 60 steps"


@check("13 the torch density equals the harness's Dist.logpdf (float64), including collapsed quantiles")
def _():
    import arm_adapters as AA
    r = np.random.default_rng(0); worst = 0.0; n_collapsed = 0
    for k in range(80):
        sc = 10 ** r.uniform(-3, 3)
        if k % 10 == 0:
            q = np.full(21, 0.7 * sc); n_collapsed += 1                     # a flat series: every quantile equal
        else:
            q = np.sort(r.standard_normal(21)) * sc + r.standard_normal() * sc
        y = float(q[10] + (0.0 if k % 20 == 0 else r.standard_normal() * 1.5 * sc))
        ref = AA.fixed_bandwidth_quantile_dist(AA.LEVELS21, q, spacing_multiplier=0.5).logpdf(y)
        got = float(F.recon_logpdf(torch.from_numpy(q[None] / sc), torch.tensor([y / sc], dtype=torch.float64),
                                   torch.tensor([sc], dtype=torch.float64))[0])
        worst = max(worst, abs(max(ref, -20.0) - max(got, -20.0)))
    assert worst < 1e-6, worst
    return f"max difference after the metric's -20 floor: {worst:.1e} over 80 cases ({n_collapsed} fully collapsed)"


@check("14 the NLL on a flat context is finite with a finite (very large) gradient; training clips the norm to 1")
def _():
    q = torch.zeros(4, 21, dtype=torch.float32, requires_grad=True)
    with torch.no_grad(): q += torch.linspace(-1e-8, 1e-8, 21)
    loss = F.nll_loss(q, torch.zeros(4), torch.ones(4)); loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(q.grad).all()
    return f"loss {float(loss):+.2f} (about -log score), max |grad| {float(q.grad.abs().max()):.2e}"


print()
bad = [r for r in RESULTS if not r[1]]
print(f"{len(RESULTS) - len(bad)}/{len(RESULTS)} passed")
sys.exit(1 if bad else 0)
