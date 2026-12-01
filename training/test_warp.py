"""Machinery tests for warp.py: planted answers, nulls, identity init, causality.
    $PY test_warp.py
"""
import os, sys, math
os.environ.setdefault("TS_SYNTH", "1")
import numpy as np, torch
import warp as W

R = []
def check(name):
    def deco(fn):
        try: msg = fn(); R.append((name, True, msg or ""))
        except Exception as e: R.append((name, False, f"{type(e).__name__}: {e}"))
        print(f"{'PASS' if R[-1][1] else 'FAIL'}  {name}  {R[-1][2]}", flush=True); return fn
    return deco

def fake_series(n_series, n, u_fn, seed, nfeat=len(W.FEATURES)):
    rng = np.random.default_rng(seed); out = []
    for i in range(n_series):
        X = rng.standard_normal((n, nfeat)).astype(np.float32)
        out.append(dict(sid=f"S{seed}_{i}", side="x", lp=np.zeros(n, np.float32), X=X, u=u_fn(X, rng).astype(np.float32)))
    return out

def gain(head, norm, series):
    return float(np.mean([np.mean(r[2]) for r in W.per_series_gain(head, norm, series, window=10**9)]))

@check("1 a fresh head is exactly laplace (log r = 0 for any input)")
def _():
    h = W.make_head(len(W.FEATURES)); x = torch.randn(50, len(W.FEATURES)); u = torch.rand(50)
    assert float(h.log_r(x, u).abs().max()) < 1e-6
    return "log r = 0"

@check("2 r integrates to one (a proper density in laplace's coordinates)")
def _():
    h = W.make_head(len(W.FEATURES)); 
    with torch.no_grad(): h.bias.copy_(torch.randn(W.NBINS)); h.net[2].weight.normal_(0, 1)
    x = torch.randn(7, len(W.FEATURES))
    logits = h.bias.expand(7, -1) + h.net(x); r = W.NBINS * torch.softmax(logits, -1)
    assert torch.allclose(r.mean(-1), torch.ones(7), atol=1e-5)
    return "mean_b r_b = 1"

@check("3 R0 recovers a planted unconditional warp, U ~ Beta(0.7, 1)")
def _():
    a = 0.7
    mk = lambda X, rng: rng.random(len(X)) ** (1 / a)
    tr, dv, te = fake_series(40, 2000, mk, 1), fake_series(10, 2000, mk, 2), fake_series(10, 2000, mk, 3)
    head, norm, _ = W.fit(tr, dv, 0, steps=3000)
    g = gain(head, norm, te)
    exact = math.log(a) + (1 - a) / a                                  # E log[a U^(a-1)] = 0.0719
    # the best B-bin piecewise-constant density loses a little near u = 0 where the density diverges
    edges = np.linspace(0, 1, W.NBINS + 1); mass = edges[1:] ** a - edges[:-1] ** a
    binned = float(np.sum(mass * np.log(W.NBINS * mass)))
    assert abs(g - binned) < 0.004, (g, binned)
    return f"held-out gain {g:+.4f}; best {W.NBINS}-bin gain {binned:+.4f}; exact density {exact:+.4f}"

@check("4 R1 finds a planted conditional warp that R0 cannot (U ~ Beta(exp(0.6 x), 1))")
def _():
    mk = lambda X, rng: rng.random(len(X)) ** (1 / np.exp(0.6 * X[:, 0]))
    tr, dv, te = fake_series(40, 2000, mk, 4), fake_series(10, 2000, mk, 5), fake_series(10, 2000, mk, 6)
    h0, n0, _ = W.fit(tr, dv, 0, steps=3000); h1, n1, _ = W.fit(tr, dv, 1, steps=3000)
    g0, g1 = gain(h0, n0, te), gain(h1, n1, te)
    assert g1 > g0 + 0.03, (g0, g1)
    return f"R0 {g0:+.4f}, R1 {g1:+.4f} nats (R1 sees the feature that carries the signal)"

@check("5 nothing planted: held-out gain is ~0 for R0 and R1 (no free lunch)")
def _():
    mk = lambda X, rng: rng.random(len(X))
    tr, dv, te = fake_series(40, 2000, mk, 7), fake_series(10, 2000, mk, 8), fake_series(10, 2000, mk, 9)
    h0, n0, _ = W.fit(tr, dv, 0, steps=2000); h1, n1, _ = W.fit(tr, dv, 1, steps=2000)
    g0, g1 = gain(h0, n0, te), gain(h1, n1, te)
    assert g0 > -0.004 and g1 > -0.006 and g0 < 0.004 and g1 < 0.006, (g0, g1)
    return f"R0 {g0:+.5f}, R1 {g1:+.5f}"

@check("6 pit_tape is causal: features for y_t ignore y_t and everything after")
def _():
    r = np.random.default_rng(0); ch = (r.standard_t(4, 220) * 2).tolist()
    full = W.pit_tape(ch); cut = W.pit_tape(ch[:150])
    # row i is the forecast for target ch[i+1]; the cut tape has rows 0..148 with identical targets
    assert np.array_equal(full["X"][:149], cut["X"]), "features differ when later data is removed"
    assert np.array_equal(full["u"][:149], cut["u"]) and np.array_equal(full["lp"][:149], cut["lp"]), "PITs differ when later data is removed"
    ch2 = list(ch); ch2[150] += 50.0            # target of row 149; rows 0..148 must not move
    alt = W.pit_tape(ch2)
    assert np.array_equal(alt["X"][:150], full["X"][:150]), "features for y_150 depend on y_150 or later"
    assert np.array_equal(alt["u"][:149], full["u"][:149]) and alt["u"][149] != full["u"][149]
    assert not np.array_equal(alt["X"][150:], full["X"][150:])      # the change does reach later forecasts, as it should
    return "removing or changing later data leaves earlier rows bit-identical; y_t never enters its own features"

@check("7 laplace's PITs on a simple stationary series are close to uniform")
def _():
    r = np.random.default_rng(1); u = []
    for _ in range(6):
        e = r.standard_t(5, 700) * 1.5; x = np.zeros(700)
        for t in range(1, 700): x[t] = 0.5 * x[t - 1] + e[t]
        u.append(W.pit_tape(x.tolist())["u"][100:])
    u = np.concatenate(u); h = np.histogram(u, bins=10, range=(0, 1))[0] / len(u)
    assert abs(u.mean() - 0.5) < 0.02 and h.max() < 0.14 and h.min() > 0.07, (u.mean(), h)
    return f"PIT mean {u.mean():.3f}; decile mass min/max {h.min():.3f}/{h.max():.3f}"

@check("8 Timestral features for row i use only ch[:i+1]; Uq is monotone in the quantile level")
def _():
    import finetune as F
    model = F.build().to(F.DEVICE).eval()
    r = np.random.default_rng(2); ch = (r.standard_t(4, 260) * 2).tolist(); rows = [60, 120, 180, 240]
    d1 = W.pit_tape(ch, keep=rows)["dists"]; U1, H1 = W.timestral_features(model, F.DEVICE, ch, d1, rows)
    ch2 = list(ch); ch2[181:] = [v + 99.0 for v in ch2[181:]]            # change everything after row 180's context
    d2 = W.pit_tape(ch2, keep=rows)["dists"]; U2, H2 = W.timestral_features(model, F.DEVICE, ch2, d2, rows)
    assert np.array_equal(U1[:3], U2[:3]) and np.array_equal(H1[:3], H2[:3]), "rows 60..180 moved when only later data changed"
    assert not np.array_equal(H1[3], H2[3])                              # row 240 does see the change
    assert (np.diff(U1, axis=1) >= -1e-6).all() and U1.min() > 0 and U1.max() < 1
    assert H1.shape == (4, 384) and H1.dtype == np.float16
    return f"Uq {U1.shape}, H {H1.shape}; rows 60-180 bit-identical under later changes"

@check("9 the captured decoder state is the real input of the quantile head")
def _():
    import finetune as F, torch
    model = F.build().to(F.DEVICE).eval()
    r = np.random.default_rng(3); X = (r.standard_normal((4, 128)).cumsum(1) * 0.2).astype(np.float32)
    X = (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True); M = np.ones_like(X, dtype=bool)
    cap = []; h = model.head.register_forward_pre_hook(lambda m, a: cap.append(a[0].detach().clone()))
    with torch.no_grad():
        q = model.predict_block(torch.from_numpy(X).to(F.DEVICE), torch.from_numpy(M).to(F.DEVICE), torch.arange(4, device=F.DEVICE), 1)
        again = model.head(cap[-1])                                       # normalised-space quantiles from the captured state
    h.remove()
    assert cap[-1].shape == (4, 1, 384) and again.shape == (4, 32, 21)
    assert bool((again[..., 1:] >= again[..., :-1]).all()) and bool(torch.isfinite(again).all())
    return "captured (4,1,384) -> head -> (4,32,21) non-crossing"

print(); bad = [x for x in R if not x[1]]; print(f"{len(R)-len(bad)}/{len(R)} passed"); sys.exit(1 if bad else 0)
