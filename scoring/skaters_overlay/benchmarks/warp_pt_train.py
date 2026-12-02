"""Fit the partition tree / forest PIT warp (partition_warp.py) on laplace's tapes and compare it with the fixed-bin head R1 on the
same rows (skaters#423).

    WARP_RUNS=~/github/tsfm-finetune/runs W_TAG=_h1000 python benchmarks/warp_pt_train.py

Train/dev split as warp_train.ladder (dev = train-side series with crc32(sid) % 5 == 0); the valid side is held out and reported per
series: the paired log-score increment log r_lambda(u | x) in nats, DM win/draw/loss against laplace (predictions.dm_contest, the
canonical test), and the same for R1 from its saved head, on exactly the same rows. Shrinkage lambda, leaf support and leaf count are
chosen on the dev slice only. Writes benchmarks/warp_heads/warp_<arm><tag>_PT.pkl and _PF.pkl for the canonical arm.
"""
from __future__ import annotations
import os
import pickle
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
import partition_warp as PW                         # noqa: E402
import warp_train as W                              # noqa: E402
import predictions as P                             # noqa: E402

ARM, TAG = W.ARM, W.TAG
MAXROWS = int(os.environ.get("PT_MAXROWS", 800000))
WINDOW = W.TEST
LAMS = (0.25, 0.5, 0.75, 1.0)


def r1_log_r(series_rows, alpha=None):
    """log r of the saved R1 head on the given (X, u) rows, with its dev-chosen shrinkage."""
    import torch
    ck = torch.load(os.path.join(W.HEADS, f"warp_{ARM}{TAG}_R1.pt"), map_location="cpu", weights_only=False)
    head = W.make_head(ck["n_feat"], hidden=ck["hidden"], nbins=ck["nbins"]); head.load_state_dict(ck["state"]); head.eval()
    out = []
    for X, u in series_rows:
        x = torch.from_numpy(np.clip((X - ck["mu"]) / ck["sd"], -6, 6).astype(np.float32))
        with torch.no_grad():
            out.append(head.log_r(x, torch.from_numpy(u), alpha=ck["alpha"] if alpha is None else alpha).numpy())
    return out


def held_out_table(name, lr_rows, lp_rows, rng):
    gains = np.array([float(np.mean(lr)) for lr in lr_rows]); w = d = l = 0
    for lp, lr in zip(lp_rows, lr_rows):
        v, *_ = P.dm_contest(lp + lr, lp); w += v == "A"; l += v == "B"; d += v == "draw"
    boots = [np.median(rng.choice(gains, len(gains))) for _ in range(1000)]
    print(f"{name:34s} held-out n={len(gains)} W/D/L {w}/{d}/{l}  median {np.median(gains):+.4f} "
          f"[{np.percentile(boots, 2.5):+.4f},{np.percentile(boots, 97.5):+.4f}]  mean {gains.mean():+.4f} nats vs laplace", flush=True)


def main():
    rng = np.random.default_rng(0)
    series = W.load_tapes(os.path.join(W.RUNS, f"tapes_{ARM}{TAG}.npz"))
    train_all = [s for s in series if s["side"] == "train"]; valid = [s for s in series if s["side"] == "valid"]
    dev = [s for s in train_all if zlib.crc32(s["sid"].encode()) % 5 == 0]
    train = [s for s in train_all if zlib.crc32(s["sid"].encode()) % 5 != 0]
    Xt = np.concatenate([s["X"] for s in train]); Ut = np.concatenate([s["u"] for s in train])
    Xd = np.concatenate([s["X"] for s in dev]); Ud = np.concatenate([s["u"] for s in dev])
    if len(Ut) > MAXROWS:
        idx = rng.choice(len(Ut), MAXROWS, replace=False); Xt, Ut = Xt[idx], Ut[idx]
    print(f"[pt] train {len(train)} series / {len(Ut)} rows (cap {MAXROWS}), dev {len(dev)} / {len(Ud)}, held-out {len(valid)} series; "
          f"{Xt.shape[1]} features", flush=True)
    r1_dev = np.concatenate(r1_log_r([(Xd, Ud)])).mean()
    print(f"[pt] R1 (fixed 20-bin conditional head) dev gain {r1_dev:+.5f}", flush=True)

    best = (-np.inf, None, None, None)
    for min_leaf in (1000, 4000, 16000):
        for max_leaves in (64, 256, 1024):
            t0 = time.time()
            T = PW.PartitionTree(min_leaf=min_leaf, max_leaves=max_leaves).fit(Xt, Ut)
            g = {lam: T.log_r(Xd, Ud, lam).mean() for lam in LAMS}
            lam = max(g, key=g.get)
            print(f"  tree min_leaf {min_leaf:5d} max_leaves {max_leaves:4d}: {T.n_leaves:4d} leaves, dev gain {g[lam]:+.5f} at lambda {lam}  "
                  f"(lambda 1: {g[1.0]:+.5f})  ({time.time() - t0:.0f}s)", flush=True)
            if g[lam] > best[0]:
                best = (g[lam], T, lam, (min_leaf, max_leaves))
    g_tree, T, lam_t, cfg = best
    print(f"[pt] best tree {cfg}: dev gain {g_tree:+.5f} (lambda {lam_t}) vs R1 {r1_dev:+.5f}", flush=True)
    t0 = time.time()
    Fo = PW.PartitionForest(n_trees=8, feature_frac=0.6, bootstrap=0.7, min_leaf=cfg[0], max_leaves=cfg[1]).fit(Xt, Ut)
    gf = {lam: Fo.log_r(Xd, Ud, lam).mean() for lam in LAMS}; lam_f = max(gf, key=gf.get)
    print(f"[pt] forest (8 trees): dev gain {gf[lam_f]:+.5f} at lambda {lam_f} ({time.time() - t0:.0f}s)", flush=True)

    os.makedirs(W.HEADS, exist_ok=True)
    for name, model, lam in (("PT", T, lam_t), ("PF", Fo, lam_f)):
        with open(os.path.join(W.HEADS, f"warp_{ARM}{TAG}_{name}.pkl"), "wb") as fh:
            pickle.dump(dict(model=model, lam=lam, cfg=cfg), fh)
    # held-out, per series, same rows for all three
    rows = [(s["X"][-WINDOW:], s["u"][-WINDOW:]) for s in valid]; lps = [s["lp"][-WINDOW:] for s in valid]
    held_out_table("R1 fixed-bin head", r1_log_r(rows), lps, rng)
    held_out_table(f"Partition tree {cfg} lambda {lam_t}", [T.log_r(X, u, lam_t) for X, u in rows], lps, rng)
    held_out_table(f"Partition forest lambda {lam_f}", [Fo.log_r(X, u, lam_f) for X, u in rows], lps, rng)
    # tree minus R1, paired per series
    d = np.array([float(np.mean(a) - np.mean(b)) for a, b in zip([T.log_r(X, u, lam_t) for X, u in rows], r1_log_r(rows))])
    print(f"[pt] tree - R1 per series: median {np.median(d):+.4f} nats, tree better on {100 * (d > 0).mean():.1f}% of {len(d)} series", flush=True)


if __name__ == "__main__":
    main()
