"""finetune_mix.py plus a symmetry augmentation: train Timestral to treat the fractional-difference views of a series alike.

For a series with levels L and changes D = (1-B) L, the view of order d is y' = (1-B)^d L = (1-B)^(d-1) D (d = 0 levels, d = 1
changes; transform.fractional_difference). Forecasting the next value of the view and forecasting the next change are the same
problem up to a shift known at the origin: next change = next view value - s, s = sum_{j>=1} pi_j D_{t-j}. Pinball is invariant
to that shift, so the supervised loss in the view's own coordinates IS the loss on the next change. Each training window
draws its own d, so one model has to forecast every view well, which is the symmetry.

  FRED windows (changes in the corpus): view built from the changes with the (1-B)^(d-1) weights; loss = pinball in view
      coordinates + 0.1 * recon NLL in CHANGE coordinates (the metric), as finetune.py's "mix".
  GIFT windows (levels): view = (1-B)^d of the level, 32-step block pinball in view coordinates; the L1 pull toward the released
      model is applied to the d = 0 windows only (the official benchmark forecasts levels).

    SYM_DMAX=2 draws d on (0, 2) (d > 1: over-differencing) and SYM_K=3 views per window, all drawn alike, and SYM_CONS=1 pulls every view toward the
    consensus (mean of the transported next-change quantiles) of the window's views.
    env (plus finetune.py / finetune_mix.py's): SYM_AUG=1 (0 = plain mix), SYM_WINDOW=64 (memory of the weights),
      SYM_P1=0.3 (share of FRED windows at d = 1), SYM_G0=0.4, SYM_G1=0.2 (share of GIFT windows at d = 0 and d = 1);
      the rest are drawn uniformly on (0, 1).
"""
from __future__ import annotations
import math
import os
import random
import time

import numpy as np
import torch

import finetune as F
import finetune_mix as G

AUG = int(os.environ.get("SYM_AUG", 1))
W = int(os.environ.get("SYM_WINDOW", 64))
P1 = float(os.environ.get("SYM_P1", 0.3))
G0 = float(os.environ.get("SYM_G0", 0.4))
G1 = float(os.environ.get("SYM_G1", 0.2))
DMAX = float(os.environ.get("SYM_DMAX", 2.0))     # views are drawn on (0, DMAX); d > 1 is over-differencing (d = 2: second difference)
CONS = float(os.environ.get("SYM_CONS", 1.0))     # weight of the cross-view consistency term (0 = plain augmentation)
NV = int(os.environ.get("SYM_K", 3))              # views per FRED window, all drawn the same way (no privileged view)
GRID = [float(x) for x in os.environ.get("SYM_GRID", "").split(",") if x]   # fixed views for EVERY FRED window (overrides SYM_K)
NWIN = int(os.environ.get("SYM_NWIN", 0))         # FRED windows per batch (default: the FRED share of the batch)
if GRID:
    NV = len(GRID)
H = G.H


def pi_weights(d):                    # (1-B)^(d-1): d = 1 -> (1, 0, ...), d = 0 -> all ones
    a, w = 1.0 - d, [1.0]
    for j in range(1, W):
        w.append(w[-1] * (j - 1 + a) / j)
    return np.asarray(w)


def fd_weights(d):                    # (1-B)^d
    w = [1.0]
    for j in range(1, W):
        w.append(-w[-1] * (d - j + 1) / j)
    return np.asarray(w)


def scale_of(ctx):
    s = float(ctx.std()) if len(ctx) > 1 else 0.0
    return s if s > 1e-12 else (float(np.abs(ctx).mean()) if len(ctx) else 0.0) or 1.0


def fred_view_item(a, t, d):
    """One FRED window at origin t of the change series a, view order d. Returns the scaled context (CTX,), mask, the scaled
    view target, the view scale, the shift s, and the change-coordinate scale (for the NLL)."""
    seg = np.asarray(a[max(0, t - F.CTX - W + 1):t + 1], float)
    y = np.convolve(seg, pi_weights(d))[:len(seg)]
    shift = float(y[-1] - seg[-1])
    ctx = y[-1 - F.CTX:-1] if len(y) > F.CTX else y[:-1]
    sv = scale_of(ctx)
    sc = scale_of(np.asarray(a[max(0, t - F.CTX):t], float))
    return ctx / sv, y[-1] / sv, sv, shift, sc, float(a[t])


def fred_batch(series, rng, size):
    """Each window is seen through NV views, each drawn the same way (d = 1 with probability P1, else uniform on (0, DMAX)), so no
    view is privileged. Returns NV tuples (X, M, Yv, Sv, Sh, Sc, Dl); Sc and Dl are the same for every view of a window."""
    out = []
    for _ in range(NV):
        out.append([np.zeros((size, F.CTX), np.float32), np.zeros((size, F.CTX), bool)] + [np.zeros(size, np.float32) for _ in range(5)])
    for i in range(size):
        _, a = series[rng.integers(len(series))]
        t = int(rng.integers(32, len(a)))
        ds = GRID if GRID else [1.0 if (not AUG or rng.random() < P1) else float(rng.random()) * DMAX for _ in range(NV)]
        for arrs, d in zip(out, ds):
            ctx, yv, sv, sh, sc, dl = fred_view_item(a, t, d)
            arrs[0][i, F.CTX - len(ctx):] = ctx; arrs[1][i, F.CTX - len(ctx):] = True
            for k, v in enumerate((yv, sv, sh, sc, dl)):
                arrs[2 + k][i] = v
    return tuple(out)


def gift_view_batch(series, names, rng, size):
    """gift_batch with a per-window view order d; returns d too (the d = 0 windows are distilled)."""
    X = np.zeros((size, F.CTX), np.float32); M = np.zeros((size, F.CTX), bool)
    Y = np.zeros((size, H), np.float32); YM = np.zeros((size, H), bool); Dd = np.zeros(size, np.float32)
    by = {}
    for n, a in series:
        by.setdefault(n, []).append(a)
    for i in range(size):
        pool = by[names[int(rng.integers(len(names)))]]
        a = pool[int(rng.integers(len(pool)))]
        t = int(rng.integers(32, len(a) - H + 1))
        u = rng.random()
        d = 0.0 if (not AUG or u < G0) else (1.0 if u < G0 + G1 else float(rng.random()) * DMAX)
        lo = max(0, t - F.CTX - W + 1)
        seg = np.asarray(a[lo:t + H], float)
        ok = np.isfinite(seg)
        if d > 0:
            filled = np.where(ok, seg, 0.0)
            for k in range(1, len(filled)):                                   # forward fill the gaps before differencing
                if not ok[k]:
                    filled[k] = filled[k - 1]
            seg = np.convolve(filled, fd_weights(d))[:len(filled)]
        off = t - lo
        ctx, tgt = seg[max(0, off - F.CTX):off], seg[off:off + H]
        cok, tok = ok[max(0, off - F.CTX):off], ok[off:off + H]
        if cok.sum() < 2:
            ctx, cok = np.zeros(1), np.zeros(1, bool)
        s = scale_of(ctx[cok]) if cok.any() else 1.0
        X[i, F.CTX - len(ctx):] = np.where(cok, ctx / s, 0.0); M[i, F.CTX - len(ctx):] = cok
        Y[i, :len(tgt)] = np.where(tok, tgt / s, 0.0); YM[i, :len(tgt)] = tok; Dd[i] = d
    return X, M, Y, YM, Dd


def eval_view(model, dev, d, n_series=60):
    """Mean one-step log score (change coordinates, the metric's reconstruction and floor) of the model fed the view of order d."""
    from arm_adapters import fixed_bandwidth_quantile_dist, LEVELS21
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for _sid, a in dev[:n_series]:
            n = len(a)
            rows = [fred_view_item(a, t, d) for t in range(n - F.TEST, n)]
            X = np.zeros((len(rows), F.CTX), np.float32); M = np.zeros((len(rows), F.CTX), bool)
            for j, r in enumerate(rows):
                X[j, F.CTX - len(r[0]):] = r[0]; M[j, F.CTX - len(r[0]):] = True
            q = F.forward_q(model, X, M).float().cpu().numpy()
            for j, r in enumerate(rows):
                qc = q[j] * r[2] - r[3]                                         # next-change quantiles, raw units
                lp = fixed_bandwidth_quantile_dist(LEVELS21, qc, spacing_multiplier=0.5).logpdf(r[5])
                tot += max(lp, -20.0) if math.isfinite(lp) else -20.0; cnt += 1
    return tot / cnt


def main():
    random.seed(F.SEED); np.random.seed(F.SEED); torch.manual_seed(F.SEED)
    rng = np.random.default_rng(F.SEED)
    train, dev, valid = F.load_corpus()
    gift, names = G.load_gift()
    print(f"FRED train {len(train)}, dev {len(dev)}; GIFT {len(gift)} series / {len(names)} datasets; aug {AUG} window {W} "
          f"p1 {P1} g0 {G0} g1 {G1}; device {F.DEVICE}", flush=True)
    model = F.build()
    frozen = F.build().to(F.DEVICE).eval()
    for p in frozen.parameters():
        p.requires_grad_(False)
    params = F.choose_trainable(model)
    model.to(F.DEVICE).train()
    levels21 = torch.tensor(model.config.quantile_knots, device=F.DEVICE)
    opt = torch.optim.AdamW(params, lr=F.LR, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 50) * 0.5 * (1 + math.cos(math.pi * min(s, F.STEPS) / F.STEPS)))
    n_g = int(round(F.BATCH * G.GIFT_FRAC)); n_f = NWIN or (F.BATCH - n_g)
    dv = lambda a: torch.from_numpy(a).to(F.DEVICE)

    def report(step):
        model.eval()
        r = F.evaluate(model, frozen, dev, levels21)
        t, z = r["tuned"], r["zero-shot"]
        msg = f"  dev step {step}: FRED d=1 log score delta {t[1]-z[1]:+.4f} (median {np.median(t[2]-z[2]):+.4f})"
        for d in (0.0, 0.5, 1.5):                                                    # the symmetry: other views, same target
            msg += f" | d={d}: tuned {eval_view(model, dev, d):+.3f} vs zero-shot {eval_view(frozen, dev, d):+.3f}"
        gr = np.random.default_rng(999)
        Xg, Mg, Yg, YMg, Dg = gift_view_batch(gift, names, gr, 256)
        with torch.no_grad():
            pt = float(G.block_pinball(G.forward_block(model, Xg, Mg), dv(Yg), dv(YMg), levels21))
            pz = float(G.block_pinball(G.forward_block(frozen, Xg, Mg), dv(Yg), dv(YMg), levels21))
        print(msg + f" | GIFT view pinball {pt:.4f} vs zero-shot {pz:.4f} ({100*(pt/pz-1):+.1f}%)", flush=True)
        model.train()

    t0 = time.time()
    report(0)
    run = 0.0
    for step in range(1, F.STEPS + 1):
        views = fred_batch(train, rng, n_f)
        loss = 0.0
        qcs = []
        for X, M, Yv, Sv, Sh, Sc, Dl in views:
            q = F.forward_q(model, X, M)
            yv, sv, sh, sc, dl = dv(Yv), dv(Sv), dv(Sh), dv(Sc), dv(Dl)
            loss = loss + F.pinball(q, yv, levels21)                              # view coordinates (= change pinball up to scale)
            qc = (q * sv[:, None] - sh[:, None]) / sc[:, None]                    # next-change quantiles, in change units / change scale
            loss = loss + 0.1 * F.nll_loss(qc, dl / sc, sc)
            qcs.append(qc)
        if CONS > 0:                    # one forecast of the next change, whatever the view: every view is pulled toward the
            qbar = torch.stack(qcs).mean(0).detach()       # consensus (mean of the transported quantiles, the 1-D barycentre)
            loss = loss + CONS * sum((qk - qbar).abs().mean() for qk in qcs) / len(qcs)
        if n_g:
            Xg, Mg, Yg, YMg, Dg = gift_view_batch(gift, names, rng, n_g)
            qg = G.forward_block(model, Xg, Mg)
            ymg = dv(YMg)
            lg = G.block_pinball(qg, dv(Yg), ymg, levels21)
            if G.DISTILL > 0:
                with torch.no_grad():
                    qt = G.forward_block(frozen, Xg, Mg)
                w = (ymg & dv(Dg == 0.0))[:, :, None].float()                   # distill the level (d = 0) windows only
                lg = lg + G.DISTILL * ((qg - qt).abs() * w).sum() / (w.sum() * qg.shape[-1]).clamp_min(1.0)
            loss = loss + lg
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        run = 0.98 * run + 0.02 * float(loss) if step > 1 else float(loss)
        if step % 25 == 0:
            print(f"step {step:5d} loss {run:.4f} ({(time.time()-t0)/step:.2f}s/step)", flush=True)
        if step % F.EVAL_EVERY == 0 or step == F.STEPS:
            report(step)
            F.save(model, os.path.join(F.OUT, f"step{step:06d}"))
    F.save(model, F.OUT)
    print(f"saved {F.OUT}", flush=True)


if __name__ == "__main__":
    main()
