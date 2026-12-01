"""Fine-tune Timestral on the skaters FRED change-series corpus (cross-series, family split).

Not laplace, not the learned model: this adapts an open foundation model's weights.
Train on series whose FRED family lands in the train half (learned_split.split_of),
score on the held-out half, one step ahead, against the same model before training.

    SKATERS=~/github/skaters PY=~/github/skaters/.venv-timestral/bin/python
    $PY finetune.py                                  # real corpus
    TS_SYNTH=1 TS_STEPS=40 $PY finetune.py           # smoke, no corpus needed

Environment (defaults in brackets):
    TS_SIZE [28M]   TS_ARM [weekly]   TS_CTX [128, multiple of 32]   TS_DEVICE [mps|cpu]
    TS_TRAIN [head|last|full; last]   TS_STEPS [2000]   TS_BATCH [64]   TS_LR [2e-5]
    TS_EVAL_EVERY [250]   TS_EVAL_SERIES [100]   TS_OUT [runs/<size>_<arm>_<mode>]   SKATERS [../skaters]
    TS_SYNTH [0]    synthetic series, for testing the loop without the corpus

Loss: pinball over Timestral's 21 native levels on the next change, with context and
target divided by the context's standard deviation so series are comparable. This is
the model's own objective; what the benchmark scores is log likelihood through the
fixed-bandwidth reconstruction, which is reported next to it. The saved directory
(config.json + model.safetensors) loads with TimestralForecaster.from_pretrained(path).
"""
from __future__ import annotations
import json, os, sys, time, math, shutil, random, zlib
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
# The corpus, family split, laplace baseline and density reconstruction live in skaters.
SKATERS = os.path.abspath(os.environ.get("SKATERS", os.path.join(HERE, "..", "skaters")))
sys.path.insert(0, os.path.join(SKATERS, "benchmarks"))
sys.path.insert(0, os.path.join(SKATERS, "src"))

import timestral.scaler as _TS

# MPS has no float64 and the causal scaler accumulates in float64. It only touches the
# inputs (no gradient flows through it), so run just that step on the CPU.
_orig_stats = _TS.compute_causal_statistics
def _cpu_stats(data, obs, *a, **k):
    mean, scale = _orig_stats(data.cpu(), obs.cpu(), *a, **k)
    return mean.to(data.device), scale.to(data.device)
_TS.compute_causal_statistics = _cpu_stats

from timestral.loading import load_model            # noqa: E402
from safetensors.torch import save_file             # noqa: E402

SIZE = os.environ.get("TS_SIZE", "28M")
ARM = os.environ.get("TS_ARM", "weekly")
CTX = int(os.environ.get("TS_CTX", 128))
TRAIN = os.environ.get("TS_TRAIN", "last")
STEPS = int(os.environ.get("TS_STEPS", 2000))
BATCH = int(os.environ.get("TS_BATCH", 64))
LR = float(os.environ.get("TS_LR", 2e-5))
EVAL_EVERY = int(os.environ.get("TS_EVAL_EVERY", 250))
EVAL_SERIES = int(os.environ.get("TS_EVAL_SERIES", 100))
TEST = int(os.environ.get("FM_TEST", 64))            # rolling one-step test window, as the study
SYNTH = os.environ.get("TS_SYNTH", "0") == "1"
SEED = int(os.environ.get("TS_SEED", 0))
LOSS = os.environ.get("TS_LOSS", "pinball")            # pinball | nll | mix (pinball + 0.1 * nll)
OUT = os.environ.get("TS_OUT", os.path.join(HERE, "runs", f"{SIZE}_{ARM.replace(',', '+')}_{TRAIN}"))
DEVICE = os.environ.get("TS_DEVICE", "mps" if torch.backends.mps.is_available() else "cpu")
REVISIONS = {"5M": "bdd20cfc15a3fea0e4cb5ccef37f8d3ca7aa335f",
             "28M": "180698bbf5a50dda3516aa6419798437fb03a430",
             "123M": "5a147287addda85f6acd8da3fb8858fe9af7e8f7",
             "209M": "9874d252ab0aae16f7f7c999f98f98d6ad7d8365"}
assert CTX % 32 == 0, "context must be a multiple of the 32-step patch"


# ------------------------------------------------------------------ data
def _synthetic(n_series=400, n=600):
    rng = np.random.default_rng(SEED)
    out = []
    for i in range(n_series):
        phi, sig = rng.uniform(-0.5, 0.9), 10 ** rng.uniform(-2, 1)
        df = rng.choice([3, 5, 30])
        e = rng.standard_t(df, n) * sig
        x = np.zeros(n)
        for t in range(1, n):
            x[t] = phi * x[t - 1] + e[t]
        if i % 3 == 0:
            x += 0.5 * sig * np.sin(2 * np.pi * np.arange(n) / 52)
        out.append((f"SYN{i}", x.tolist()))
    return out


def _split_of(sid):
    if SYNTH:
        return "train" if zlib.crc32(sid.encode()) % 2 == 0 else "valid"
    import learned_split
    return learned_split.split_of(sid)


def load_corpus():
    if SYNTH:
        rows = _synthetic()
    else:
        rows = []                                    # multi-corpus: TS_ARM=weekly,monthly pools several corpora
        for arm in [a for a in ARM.split(",") if a]:
            path = os.path.join(SKATERS, "benchmarks", "preds", f"_corpus_{arm}.jsonl")
            with open(path) as fh:
                for line in fh:
                    d = json.loads(line)
                    rows.append((d["sid"], d["ch"]))
    train, valid = [], []
    for sid, ch in rows:
        a = np.asarray(ch, np.float32)
        a = a[np.isfinite(a)] if not np.all(np.isfinite(a)) else a
        if len(a) < TEST + 40:
            continue
        (train if _split_of(sid) == "train" else valid).append((sid, a))
    # monitoring slice carved from the TRAIN families; the held-out half is read only by score.py
    dev = [x for x in train if zlib.crc32(x[0].encode()) % 5 == 0]
    train = [x for x in train if zlib.crc32(x[0].encode()) % 5 != 0]
    return train, dev, valid


def make_batch(series, rng, size):
    """Random (series, origin) pairs -> context (size, CTX), mask, target, scale."""
    X = np.zeros((size, CTX), np.float32)
    M = np.zeros((size, CTX), bool)
    Y = np.zeros(size, np.float32); S = np.zeros(size, np.float32)
    for i in range(size):
        _, a = series[rng.integers(len(series))]
        t = int(rng.integers(32, len(a)))            # origin: forecast a[t] from a[:t]
        ctx = a[max(0, t - CTX):t]
        s = float(ctx.std())
        s = s if s > 1e-12 else (float(np.abs(ctx).mean()) or 1.0)
        X[i, CTX - len(ctx):] = ctx / s
        M[i, CTX - len(ctx):] = True
        Y[i] = a[t] / s; S[i] = s
    return X, M, Y, S


# ------------------------------------------------------------------ model
def build():
    model = load_model(f"mistralai/Timestral-{SIZE}", device="cpu", revision=REVISIONS[SIZE])
    return model


def choose_trainable(model):
    for p in model.parameters():
        p.requires_grad_(False)
    n_layers = len(model.transformer.layers)
    def want(name):
        if TRAIN == "full":
            return True
        if name.startswith("head."):
            return True
        if TRAIN == "last":
            return name.startswith("transformer.out_norm") or any(
                name.startswith(f"transformer.layers.{i}.") for i in range(n_layers - 3, n_layers))
        return False
    ps = []
    for n, p in model.named_parameters():
        if want(n):
            p.requires_grad_(True)
            ps.append(p)
    return ps


def forward_q(model, X, M):
    """One-step quantiles (B, 21), in the units of the scaled inputs. Grad-friendly."""
    x = torch.from_numpy(X).to(DEVICE)
    m = torch.from_numpy(M).to(DEVICE)
    gid = torch.arange(x.shape[0], device=DEVICE)
    q = model.predict_block(x, m, gid, 1)            # (B, 32, 21); step 0 is the next point
    return q[:, 0, :]


LEVELS21 = [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99]


def recon_logpdf(q, y, s, levels=LEVELS21, spacing_multiplier=0.5):
    """Log density, in RAW units, of the harness's fixed-bandwidth reconstruction of quantiles q
    (arm_adapters.fixed_bandwidth_quantile_dist), evaluated at y. A differentiable port.

    q (B,Q) and y (B,) are in scaled units (raw / s); s (B,) is the scale. The density is a Gaussian
    mixture centred on the quantiles with weight (upper - lower)/2 of the neighbouring levels and
    bandwidth spacing_multiplier * local spacing, floored at 1e-9 in raw units."""
    lv = torch.tensor(levels, dtype=q.dtype, device=q.device)
    lo = torch.cat([torch.zeros(1, dtype=q.dtype, device=q.device), lv[:-1]])
    hi = torch.cat([lv[1:], torch.ones(1, dtype=q.dtype, device=q.device)])
    w = ((hi - lo) / 2).clamp_min(1e-6)
    sp = torch.cat([(q[:, 1:2] - q[:, 0:1]).abs(), (q[:, 2:] - q[:, :-2]).abs() / 2,
                    (q[:, -1:] - q[:, -2:-1]).abs()], dim=1)
    sig = torch.maximum(spacing_multiplier * sp, (1e-9 / s)[:, None])
    logn = -0.5 * ((y[:, None] - q) / sig) ** 2 - torch.log(sig) - 0.5 * math.log(2 * math.pi)
    lp = torch.logsumexp(torch.log(w) + logn, dim=1) - torch.log(w.sum())
    return lp - torch.log(s)


def nll_loss(q, y, s):
    """Negative reconstructed log score, floored at -20 like the metric, averaged over the batch."""
    return -torch.clamp(recon_logpdf(q, y, s), min=-20.0).mean()


def pinball(q, y, levels):
    e = y[:, None] - q
    return torch.maximum(levels * e, (levels - 1.0) * e).mean()


# ------------------------------------------------------------------ evaluation
def evaluate(model, frozen, valid, levels21, rng_seed=123):
    """Scale-free pinball and log score (fixed-bandwidth reconstruction) on the last
    TEST one-step points of up to EVAL_SERIES held-out series; model vs the frozen
    zero-shot copy on identical contexts."""
    from arm_adapters import fixed_bandwidth_quantile_dist, LEVELS21
    pick = valid[:EVAL_SERIES]
    out = {}
    for tag, mdl in (("tuned", model), ("zero-shot", frozen)):
        mdl.eval()
        pin, lp, cnt = 0.0, 0.0, 0; per = []
        with torch.no_grad():
            for sid, a in pick:
                n = len(a)
                X = np.zeros((TEST, CTX), np.float32); M = np.zeros((TEST, CTX), bool)
                Y = np.zeros(TEST, np.float32); S = np.zeros(TEST, np.float32)
                for j, t in enumerate(range(n - TEST, n)):
                    ctx = a[max(0, t - CTX):t]
                    s = float(ctx.std()); s = s if s > 1e-12 else (float(np.abs(ctx).mean()) or 1.0)
                    X[j, CTX - len(ctx):] = ctx / s; M[j, CTX - len(ctx):] = True
                    Y[j] = a[t] / s; S[j] = s
                q = forward_q(mdl, X, M)
                y = torch.from_numpy(Y).to(DEVICE)
                pin += float(pinball(q, y, levels21)) * TEST
                qn = q.float().cpu().numpy(); ser = 0.0
                for j in range(TEST):
                    d = fixed_bandwidth_quantile_dist(LEVELS21, qn[j] * S[j], spacing_multiplier=0.5)
                    v = d.logpdf(float(Y[j] * S[j]))
                    v = max(v, -20.0) if math.isfinite(v) else -20.0     # the metric's floor
                    lp += v; ser += v
                per.append(ser / TEST); cnt += TEST
        out[tag] = (pin / cnt, lp / cnt, np.array(per))
    return out


def save(model, path):
    os.makedirs(path, exist_ok=True)
    model.config.save(os.path.join(path, "config.json"))
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(sd, os.path.join(path, "model.safetensors"))


def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    train, dev, valid = load_corpus()
    print(f"[{ARM}{' synthetic' if SYNTH else ''}] train {len(train)} series, dev {len(dev)} (monitoring), held-out {len(valid)} (not read here); "
          f"device {DEVICE}, mode {TRAIN}, loss {LOSS}, lr {LR}, batch {BATCH}, ctx {CTX}", flush=True)
    if len(train) < 10 or len(dev) < 5:
        sys.exit("too few series on one side of the split; let the corpus build further")

    model = build()
    frozen = build().to(DEVICE).eval()
    for p in frozen.parameters():
        p.requires_grad_(False)
    params = choose_trainable(model)
    model.to(DEVICE).train()
    print(f"trainable parameters: {sum(p.numel() for p in params):,} of "
          f"{sum(p.numel() for p in model.parameters()):,}", flush=True)
    levels21 = torch.tensor(model.config.quantile_knots, device=DEVICE)
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 50) * 0.5 * (1 + math.cos(math.pi * min(s, STEPS) / STEPS)))

    def report(step):
        r = evaluate(model, frozen, dev, levels21)
        model.train()
        t, z = r["tuned"], r["zero-shot"]; dd = t[2] - z[2]
        print(f"  dev step {step}: pinball tuned {t[0]:.4f} vs zero-shot {z[0]:.4f} | "
              f"log score delta mean {t[1]-z[1]:+.4f}, median {np.median(dd):+.4f} nats | "
              f"series better/worse {int((dd > 1e-3).sum())}/{int((dd < -1e-3).sum())} of {len(dd)}", flush=True)
        return r

    t0 = time.time()
    report(0)
    run = 0.0
    for step in range(1, STEPS + 1):
        X, M, Y, S = make_batch(train, rng, BATCH)
        q = forward_q(model, X, M)
        y_t, s_t = torch.from_numpy(Y).to(DEVICE), torch.from_numpy(S).to(DEVICE)
        if LOSS == "pinball":
            loss = pinball(q, y_t, levels21)
        elif LOSS == "nll":
            loss = nll_loss(q, y_t, s_t)
        else:                                                  # mix: the model's own loss plus the metric
            loss = pinball(q, y_t, levels21) + 0.1 * nll_loss(q, y_t, s_t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        run = 0.98 * run + 0.02 * float(loss) if step > 1 else float(loss)
        if step % 25 == 0:
            print(f"step {step:5d} loss {run:.4f} ({(time.time()-t0)/step:.2f}s/step)", flush=True)
        if step % EVAL_EVERY == 0 or step == STEPS:
            report(step)
            save(model, os.path.join(OUT, f"step{step:06d}"))
    save(model, OUT)
    print(f"saved {OUT}", flush=True)


if __name__ == "__main__":
    main()
