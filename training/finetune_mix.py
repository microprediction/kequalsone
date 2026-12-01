"""Fine-tune Timestral-28M on FRED (one-step, as finetune.py) AND on GIFT-Eval pretraining windows (raw levels, 32-step block
targets), with an optional distillation term pulling the model toward the released one on the GIFT windows.

The aim is one model that beats the released checkpoint on econ (FRED canonical scoring) and on the official GIFT-Eval protocol.
GIFT windows come from Salesforce/GiftEvalPretrain (built to have no overlap with the benchmark's test windows), compacted by
gift_prep.py. Nothing from the benchmark datasets themselves is used.

    env (in addition to finetune.py's TS_*):  TS_ARM=weekly  TS_TRAIN=full  TS_LOSS=mix  TS_LR=2e-5  TS_STEPS=6000
      MIX_GIFT_FRAC   share of each batch that is GIFT windows (default 0.5)
      MIX_DISTILL     weight of the distillation term on the GIFT windows (default 1.0; 0 = off)
      MIX_CORPUS      path of the npz from gift_prep.py (default runs/gift_pretrain_corpus.npz)
      TS_OUT, TS_SEED as usual
"""
from __future__ import annotations
import math
import os
import random
import sys
import time

import numpy as np
import torch

import finetune as F

GIFT_FRAC = float(os.environ.get("MIX_GIFT_FRAC", 0.5))
DISTILL = float(os.environ.get("MIX_DISTILL", 1.0))
CORPUS = os.environ.get("MIX_CORPUS", os.path.join(F.HERE, "runs", "gift_pretrain_corpus.npz"))
H = 32                                                    # one block: patch_size steps


def load_gift():
    z = np.load(CORPUS)
    vals, off, ds = z["vals"], z["off"], z["ds"]
    series = [(str(ds[i]), vals[off[i]:off[i + 1]]) for i in range(len(ds))]
    names = sorted({n for n, _ in series})
    return series, names


def gift_batch(series, names, rng, size):
    """Windows: context = up to CTX values (left padded, NaN masked) and the next H values as targets. Sampled uniformly over
    datasets first so the few huge ones do not dominate. Scaled by the context's std (loss is scale free)."""
    X = np.zeros((size, F.CTX), np.float32); M = np.zeros((size, F.CTX), bool)
    Y = np.zeros((size, H), np.float32); YM = np.zeros((size, H), bool)
    by = {}
    for n, a in series:
        by.setdefault(n, []).append(a)
    for i in range(size):
        pool = by[names[int(rng.integers(len(names)))]]
        a = pool[int(rng.integers(len(pool)))]
        t = int(rng.integers(32, len(a) - H + 1))
        ctx = a[max(0, t - F.CTX):t]
        ok = np.isfinite(ctx)
        c = ctx[ok]
        s = float(c.std()) if len(c) > 1 else 0.0
        s = s if s > 1e-12 else (float(np.abs(c).mean()) if len(c) else 0.0) or 1.0
        X[i, F.CTX - len(ctx):] = np.where(ok, ctx / s, 0.0)
        M[i, F.CTX - len(ctx):] = ok
        tgt = a[t:t + H]
        tok = np.isfinite(tgt)
        Y[i] = np.where(tok, tgt / s, 0.0); YM[i] = tok
    return X, M, Y, YM


def forward_block(model, X, M):
    x = torch.from_numpy(X).to(F.DEVICE); m = torch.from_numpy(M).to(F.DEVICE)
    gid = torch.arange(x.shape[0], device=F.DEVICE)
    return model.predict_block(x, m, gid, 1)              # (B, H, 21)


def block_pinball(q, y, ym, levels):
    e = y[:, :, None] - q
    l = torch.maximum(levels * e, (levels - 1.0) * e)
    w = ym[:, :, None].float()
    return (l * w).sum() / (w.sum() * q.shape[-1]).clamp_min(1.0)


def main():
    random.seed(F.SEED); np.random.seed(F.SEED); torch.manual_seed(F.SEED)
    rng = np.random.default_rng(F.SEED)
    train, dev, valid = F.load_corpus()
    gift, names = load_gift()
    print(f"FRED train {len(train)}, dev {len(dev)}; GIFT pretrain windows from {len(gift)} series in {len(names)} datasets; "
          f"gift frac {GIFT_FRAC}, distill {DISTILL}, device {F.DEVICE}", flush=True)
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
    n_g = int(round(F.BATCH * GIFT_FRAC)); n_f = F.BATCH - n_g

    def report(step):
        r = F.evaluate(model, frozen, dev, levels21)
        model.train()
        t, z = r["tuned"], r["zero-shot"]; dd = t[2] - z[2]
        # held-out GIFT windows: tuned vs zero-shot pinball (fresh draws from the same corpus, fixed seed)
        gr = np.random.default_rng(999)
        Xg, Mg, Yg, YMg = gift_batch(gift, names, gr, 256)
        yg, ymg = torch.from_numpy(Yg).to(F.DEVICE), torch.from_numpy(YMg).to(F.DEVICE)
        with torch.no_grad():
            model.eval()
            pt = float(block_pinball(forward_block(model, Xg, Mg), yg, ymg, levels21))
            pz = float(block_pinball(forward_block(frozen, Xg, Mg), yg, ymg, levels21))
            model.train()
        print(f"  dev step {step}: FRED log score delta mean {t[1]-z[1]:+.4f} median {np.median(dd):+.4f} | "
              f"GIFT block pinball tuned {pt:.4f} vs zero-shot {pz:.4f} ({100*(pt/pz-1):+.1f}%)", flush=True)

    t0 = time.time()
    report(0)
    run = 0.0
    for step in range(1, F.STEPS + 1):
        X, M, Y, S = F.make_batch(train, rng, n_f)
        q = F.forward_q(model, X, M)
        y_t, s_t = torch.from_numpy(Y).to(F.DEVICE), torch.from_numpy(S).to(F.DEVICE)
        loss = F.pinball(q, y_t, levels21) + 0.1 * F.nll_loss(q, y_t, s_t)              # FRED part: finetune.py's "mix"
        if n_g:
            Xg, Mg, Yg, YMg = gift_batch(gift, names, rng, n_g)
            qg = forward_block(model, Xg, Mg)
            yg, ymg = torch.from_numpy(Yg).to(F.DEVICE), torch.from_numpy(YMg).to(F.DEVICE)
            lg = block_pinball(qg, yg, ymg, levels21)
            if DISTILL > 0:
                with torch.no_grad():
                    qt = forward_block(frozen, Xg, Mg)
                w = ymg[:, :, None].float()
                lg = lg + DISTILL * ((qg - qt).abs() * w).sum() / (w.sum() * qg.shape[-1]).clamp_min(1.0)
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
