"""Train the palindrome (kequalsone.palindrome) and its equal-size control on the skaters weekly corpus, train families only.

    SKATERS=~/skaters PAL_STEPS=3000 python training/palindrome_train.py        # -> runs/palin/<tag>/{palin,control}.pt, log.json

Windows: WARM + CTX changes (the stages' scans warm up over WARM, the centre sees the last CTX) and the next change as target.
Losses: pinball at every depth (C, B, A, X) in scale-free units (the raw context's RMS), averaged; the control has the X loss
only. Dev: 10% of the train families (by family key), pinball on the next change in RMS units, the same for both models.
"""
from __future__ import annotations
import json
import os
import sys
import time
import zlib

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SK = os.environ.get("SKATERS", os.path.join(os.path.dirname(HERE), "..", "skaters"))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(SK, "benchmarks"))
sys.path.insert(0, os.path.join(SK, "src"))
import kequalsone.palindrome as P                  # noqa: E402
from learned_split import split_of                 # noqa: E402
import fred_universe as fu                         # noqa: E402

ARM = os.environ.get("PAL_ARM", "weekly")
TAG = os.environ.get("PAL_TAG", "weekly")
WARM, CTX = int(os.environ.get("PAL_WARM", 128)), int(os.environ.get("PAL_CTX", 128))
HIDDEN = int(os.environ.get("PAL_HIDDEN", 256))
STEPS = int(os.environ.get("PAL_STEPS", 3000))
BATCH = int(os.environ.get("PAL_BATCH", 256))
LR = float(os.environ.get("PAL_LR", 1e-3))
EVAL_EVERY = int(os.environ.get("PAL_EVAL", 100))
SEED = int(os.environ.get("PAL_SEED", 0))
OUT = os.path.join(HERE, "runs", "palin", TAG)
MODEL = os.environ.get("PAL_MODEL", "palin")      # palin: Palindrome vs Control; online: both inside kequalsone.online.SelfEval
# PAL_LOSS_W="C:0,B:0,A:0,X:1" weights the per-depth losses (default 1 each): X alone switches the deep supervision off
LOSS_W = {kv.split(":")[0]: float(kv.split(":")[1]) for kv in os.environ.get("PAL_LOSS_W", "").split(",") if kv}
L = WARM + CTX
torch.set_num_threads(int(os.environ.get("PAL_THREADS", 6)))


def load():
    """Train families only; a dev set of about 10% of the SERIES, whole families, chosen by family hash order (families are very
    unequal in size, so a plain hash of the family would make the dev share anything from 3% to 45%)."""
    by_fam = {}
    with open(os.path.join(SK, "benchmarks", "preds", f"_corpus_{ARM}.jsonl")) as fh:
        for line in fh:
            r = json.loads(line)
            if split_of(r["sid"]) != "train":
                continue
            ch = np.asarray(r["ch"][-1000:], dtype=np.float64)
            if len(ch) < L + 40:
                continue
            by_fam.setdefault(fu.family(r["sid"]), []).append(ch)
    total = sum(len(v) for v in by_fam.values())
    tr, dv, n_dev = [], [], 0
    for fam in sorted(by_fam, key=lambda f: zlib.crc32((f + "|pal").encode())):
        if n_dev < 0.1 * total and len(by_fam[fam]) <= 0.05 * total:      # no single family may be most of the dev set
            dv += by_fam[fam]; n_dev += len(by_fam[fam])
        else:
            tr += by_fam[fam]
    return tr, dv


TRANSFORM = os.environ.get("PAL_TRANSFORM", "")   # "" : the changes as they are; "exp": the LEVELS of exp(z), z a standardised level
ORDER = os.environ.get("PAL_ORDER", "ABC")


def batch(series, rng, n):
    """Windows whose centre context is not identically zero (a flat context has no scale; neither model can learn from it).
    PAL_TRANSFORM=exp: the window's changes are summed to a level, standardised to unit spread over the window, exponentiated,
    and the model is fed the LEVELS of that positive multiplicative series (target: its next level)."""
    X = np.empty((n, L)); Y = np.empty(n)
    i = 0
    while i < n:
        s = series[rng.integers(len(series))]
        t = rng.integers(L, len(s))
        if np.any(s[t - CTX:t] != 0.0):
            if TRANSFORM == "exp":
                c = s[t - L:t + 1]
                if np.mean(c[-CTX - 1:-1] != 0.0) < 0.25:   # a sticky context standardises to a few giant steps and overflows exp
                    continue
                z = np.clip(np.cumsum(c) / (c.std() * np.sqrt(L + 1) + 1e-12), -4.0, 4.0)
                e = np.exp(z)
                X[i] = e[:L]; Y[i] = e[L]
            else:
                X[i] = s[t - L:t]; Y[i] = s[t]
            i += 1
    return torch.tensor(X), torch.tensor(Y)


def scale_of(X):
    """The scale the losses are measured in: RMS of the changes over the centre's context (for level input, of its differences)."""
    v = X[:, -CTX:]
    if TRANSFORM == "exp":
        d = X[:, 1:] - X[:, :-1]                        # differences over the whole window, floored relative to the level
        return torch.maximum(torch.sqrt((d ** 2).mean(dim=1)), 1e-4 * v.abs().mean(dim=1)) + 1e-12
    return torch.sqrt((v ** 2).mean(dim=1)) + 1e-12


def losses(model, X, Y):
    res = model(X, Y)
    s = scale_of(X)
    out = {}
    if "q_in" in res:                                # SelfEval: the corrected final forecast, the base's, and the in-window ones
        out["X"] = P.pinball(res["qX"] / s[:, None], Y / s)
        out["base"] = P.pinball(res["q_base"] / s[:, None], Y / s)
        q_in, x_in = res["q_in"], X[:, -res["q_in"].shape[1]:]
        out["inwin"] = P.pinball((q_in / s[:, None, None]).reshape(-1, 21), (x_in / s[:, None]).reshape(-1))
        return out
    if "tC" in res:
        # per-stage losses in the coordinate after each stage. Stages before the scale stage are in data units (divide by s);
        # from the scale stage on, in units of its running sigma, where a collapsed sigma (a still stretch) would give targets of
        # thousands of sigma, so those are clipped at 50
        scaled = False
        for S in model.order:
            if S == "B":
                scaled = True
            tS, qS = res["t" + S], res["q" + S]
            if scaled:
                out[S] = P.pinball(torch.clamp(qS, -1e6, 1e6), torch.clamp(tS, -50.0, 50.0))
            else:
                out[S] = P.pinball(qS / s[:, None], tS / s)
    out["X"] = P.pinball(res["qX"] / s[:, None], Y / s)
    return out


def main():
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    tr, dv = load()
    os.makedirs(OUT, exist_ok=True)
    # PAL_GATE_LOGIT / PAL_LAMBDA / PAL_ALPHA: where the stages start (defaults: gates near zero, lambda 1 = identity, alpha 0.05)
    models = {"palin": P.Palindrome(CTX, HIDDEN, gate_logit=float(os.environ.get("PAL_GATE_LOGIT", -4.0)),
                                    lmbda=float(os.environ.get("PAL_LAMBDA", 1.0)), alpha=float(os.environ.get("PAL_ALPHA", 0.05)),
                                    order=ORDER),
              "control": P.Control(CTX, HIDDEN)}
    if MODEL == "online":                            # the same two bases, each inside the self-evaluation wrapper
        from kequalsone.online import SelfEval
        models = {k: SelfEval(m, CTX) for k, m in models.items()}
    # the stages' few scalar parameters (gates, alpha, lambda) may take their own learning rate (PAL_STAGE_LR; default LR):
    # at the centre's rate the gates, initialised near zero, barely move in a few thousand steps
    stage_lr = float(os.environ.get("PAL_STAGE_LR", LR))
    pal = models["palin"].base if MODEL == "online" else models["palin"]
    stage_params = list(pal.A.parameters()) + list(pal.B.parameters()) + list(pal.C.parameters())
    stage_ids = {id(p) for p in stage_params}
    rest = [p for p in models["palin"].parameters() if id(p) not in stage_ids]
    opts = {"palin": torch.optim.AdamW([{"params": rest, "lr": LR},
                                        {"params": stage_params, "lr": stage_lr, "weight_decay": 0.0}], weight_decay=1e-4),
            "control": torch.optim.AdamW(models["control"].parameters(), lr=LR, weight_decay=1e-4)}
    nparams = {k: sum(p.numel() for p in m.parameters()) for k, m in models.items()}
    print(f"[palin] train series {len(tr)}, dev {len(dv)}; L={L} ctx={CTX}; params {nparams}", flush=True)
    dev_rng = np.random.default_rng(123)
    Xd, Yd = batch(dv, dev_rng, 2048)
    log = []; best = {k: (float("inf"), None) for k in models}
    t0 = time.time()
    for step in range(1, STEPS + 1):
        X, Y = batch(tr, rng, BATCH)
        rec = {"step": step}
        for k, m in models.items():
            m.train()
            ls = losses(m, X, Y)
            loss = sum(LOSS_W.get(n, 1.0) * v for n, v in ls.items()) / sum(LOSS_W.get(n, 1.0) for n in ls)
            opts[k].zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
            opts[k].step()
            rec[k] = {n: round(v.item(), 5) for n, v in ls.items()}
        if step % EVAL_EVERY == 0 or step == STEPS:
            per = {}
            for k, m in models.items():
                m.eval()
                with torch.no_grad():
                    dl = losses(m, Xd, Yd)
                    r = m(Xd)
                    sd = scale_of(Xd)
                    e = (Yd / sd)[:, None] - r["qX"] / sd[:, None]
                    per[k] = torch.maximum(P.LEVELS21 * e, (P.LEVELS21 - 1.0) * e).mean(dim=1)   # per-window pinball, RMS units
                rec[k + "_dev"] = {n: round(v.item(), 5) for n, v in dl.items()}
            # the paired, per-window view (a mean over windows is dominated by a few high-variance ones): median of the
            # per-window pinball difference palin - control, and the share of windows where palin is better
            d = per["palin"] - per["control"]
            rec["paired_dev"] = {"median_diff": round(d.median().item(), 6), "share_palin_better": round((d < 0).double().mean().item(), 4)}
            for k, m in models.items():
                score = rec[k + "_dev"]["X"]
                if score < best[k][0]:
                    best[k] = (score, step)
                    torch.save(m.state_dict(), os.path.join(OUT, f"{k}.pt"))
            torch.save(models["palin"].state_dict(), os.path.join(OUT, "palin_last.pt"))
            torch.save(models["control"].state_dict(), os.path.join(OUT, "control_last.pt"))
            pal = models["palin"].base if MODEL == "online" else models["palin"]
            rec["stages"] = {"gates": [round(g, 3) for g in pal.A.gates().tolist()], "alpha": round(pal.B.alpha.item(), 4),
                             "lambda": round(pal.C.lmbda.item(), 4)}
            print(f"step {step:5d}  dev X pinball  palin {rec['palin_dev']['X']:.5f}  control {rec['control_dev']['X']:.5f}  "
                  f"paired median diff {rec['paired_dev']['median_diff']:+.5f} (palin better on {100 * rec['paired_dev']['share_palin_better']:.1f}%)  "
                  f"| gates {rec['stages']['gates']}  alpha {rec['stages']['alpha']}  lambda {rec['stages']['lambda']}  "
                  f"({time.time() - t0:.0f}s)", flush=True)
        log.append(rec)
        if step % EVAL_EVERY == 0:
            json.dump({"best": best, "log": log, "params": nparams}, open(os.path.join(OUT, "log.json"), "w"))
    json.dump({"best": best, "log": log, "params": nparams}, open(os.path.join(OUT, "log.json"), "w"))
    print(f"[palin] best dev X pinball: palin {best['palin'][0]:.5f} @ {best['palin'][1]}, control {best['control'][0]:.5f} @ {best['control'][1]}", flush=True)


if __name__ == "__main__":
    main()
