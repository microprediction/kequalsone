"""Partition tree / forest PIT warp with Timestral-state features (skaters#423, step 2), on the rows that carry them.

    WARP_RUNS=~/github/tsfm-finetune/runs W_TAG=_h1000 python benchmarks/warp_pt_train.py   # (step 1, laplace features)
    WARP_RUNS=~/github/tsfm-finetune/runs W_TAG=_h1000 python benchmarks/warp_pt_r2.py      # this file

Rows: warp_train.with_t5 (train side: every STRIDE-th row; valid side: the scored last TEST rows). Feature sets:
    lap   laplace state (15)                         -- as R1 and step 1
    lapq  + Timestral's 21 quantiles in laplace's coordinates (z-scores)   -- as R2a
All fits on the same train-side rows, dev = train-side series with crc32(sid) % 5 == 0 (as warp_train.ladder), shrinkage on dev.
Held-out: valid side, reported per series (paired increment log r, DM W/D/L via predictions.dm_contest) against laplace and
against the fixed-bin heads R1 / R2a from warp_train (same rows), split four ways: continuous vs sticky series (sticky = an exact
repeat among the scored targets) x design (the first 400 weekly valid econ series, examined all week) vs fresh (the rest, never
examined). Writes warp_heads/warp_<arm><tag>_PT2.pkl / _PF2.pkl (lapq features) for the canonical arm.
"""
from __future__ import annotations
import csv
import json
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

ARM, TAG, WIN = W.ARM, W.TAG, W.TEST
LAMS = (0.25, 0.5, 0.75, 1.0)
DESIGN_STORE = os.environ.get("PT_DESIGN_STORE", os.path.join(HERE, "ev_lev", "Views__weekly.csv"))


def head_log_r(rung, rows):
    import torch
    ck = torch.load(os.path.join(W.HEADS, f"warp_{ARM}{TAG}_{rung}.pt"), map_location="cpu", weights_only=False)
    h = W.make_head(ck["n_feat"], hidden=ck["hidden"], nbins=ck["nbins"]); h.load_state_dict(ck["state"]); h.eval()
    out = []
    for X, u in rows:
        x = torch.from_numpy(np.clip((X - ck["mu"]) / ck["sd"], -6, 6).astype(np.float32))
        with torch.no_grad():
            out.append(h.log_r(x, torch.from_numpy(u), alpha=ck["alpha"]).numpy())
    return out


def fit_best(Xt, Ut, Xd, Ud, label):
    best = (-np.inf, None, None, None)
    for min_leaf in (500, 1000, 4000):
        for max_leaves in (256, 1024):
            t0 = time.time()
            T = PW.PartitionTree(min_leaf=min_leaf, max_leaves=max_leaves).fit(Xt, Ut)
            g = {lam: T.log_r(Xd, Ud, lam).mean() for lam in LAMS}; lam = max(g, key=g.get)
            print(f"  [{label}] tree min_leaf {min_leaf:5d} max_leaves {max_leaves:4d}: {T.n_leaves:4d} leaves, dev {g[lam]:+.5f} "
                  f"(lambda {lam}) ({time.time() - t0:.0f}s)", flush=True)
            if g[lam] > best[0]:
                best = (g[lam], T, lam, (min_leaf, max_leaves))
    g, T, lam_t, cfg = best
    Fo = PW.PartitionForest(n_trees=8, feature_frac=0.6, bootstrap=0.7, min_leaf=cfg[0], max_leaves=cfg[1]).fit(Xt, Ut)
    gf = {lam: Fo.log_r(Xd, Ud, lam).mean() for lam in LAMS}; lam_f = max(gf, key=gf.get)
    print(f"  [{label}] best tree {cfg} dev {g:+.5f}; forest dev {gf[lam_f]:+.5f} (lambda {lam_f})", flush=True)
    return (T, lam_t), (Fo, lam_f)


def main():
    series = W.with_t5(W.load_tapes(os.path.join(W.RUNS, f"tapes_{ARM}{TAG}.npz")), os.path.join(W.RUNS, f"t5_{ARM}{TAG}.npz"))
    train_all = [s for s in series if s["side"] == "train"]; valid = [s for s in series if s["side"] == "valid"]
    dev = [s for s in train_all if zlib.crc32(s["sid"].encode()) % 5 == 0]
    train = [s for s in train_all if zlib.crc32(s["sid"].encode()) % 5 != 0]
    feats = {"lap": lambda s: s["X_lap"], "lapq": lambda s: np.concatenate([s["X_lap"], s["X_q"]], 1)}
    Ut = np.concatenate([s["u"] for s in train]); Ud = np.concatenate([s["u"] for s in dev])
    print(f"[pt2] rows with Timestral features: train {len(train)} series / {len(Ut)} rows, dev {len(dev)} / {len(Ud)}, "
          f"held-out {len(valid)} series", flush=True)
    models = {}
    for name, f in feats.items():
        Xt = np.concatenate([f(s) for s in train]); Xd = np.concatenate([f(s) for s in dev])
        models[name] = fit_best(Xt, Ut, Xd, Ud, name)
    os.makedirs(W.HEADS, exist_ok=True)
    (T2, lt2), (F2, lf2) = models["lapq"]
    for nm, (m, lam) in (("PT2", (T2, lt2)), ("PF2", (F2, lf2))):
        with open(os.path.join(W.HEADS, f"warp_{ARM}{TAG}_{nm}.pkl"), "wb") as fh:
            pickle.dump(dict(model=m, lam=lam, features="lapq"), fh)

    # held-out increments, same rows for every method
    rows_lap = [(s["X_lap"][-WIN:], s["u"][-WIN:]) for s in valid]
    rows_lq = [(np.concatenate([s["X_lap"], s["X_q"]], 1)[-WIN:], s["u"][-WIN:]) for s in valid]
    lps = [s["lp"][-WIN:] for s in valid]
    gains = {}
    for rung, rows in (("R1", rows_lap), ("R2a", rows_lq)):
        if os.path.exists(os.path.join(W.HEADS, f"warp_{ARM}{TAG}_{rung}.pt")):
            gains[f"{rung} bins/{'lap' if rung == 'R1' else 'lapq'}"] = head_log_r(rung, rows)
    for name, rows in (("lap", rows_lap), ("lapq", rows_lq)):
        (T, lt), (Fo, lf) = models[name]
        gains[f"PT tree/{name}"] = [T.log_r(X, u, lt) for X, u in rows]
        gains[f"PF forest/{name}"] = [Fo.log_r(X, u, lf) for X, u in rows]

    # subsets: sticky = exact repeat among the scored targets; design = the first 400 weekly valid econ series
    corpus = {}
    with open(os.path.join(HERE, "preds", f"_corpus_{ARM}.jsonl")) as fh:
        for line in fh:
            r = json.loads(line); corpus[r["sid"]] = np.asarray(r["ch"][-1000:], dtype=float)
    sticky = np.array([bool(np.any(corpus[s["sid"]][-WIN:] == 0.0)) if s["sid"] in corpus else False for s in valid])
    design = set()
    if os.path.exists(DESIGN_STORE):
        with open(DESIGN_STORE) as fh:
            design = {r["series"] for r in csv.DictReader(fh)}
    is_design = np.array([s["sid"] in design for s in valid])
    print(f"[pt2] held-out {len(valid)}: sticky {sticky.sum()}, continuous {(~sticky).sum()}; design {is_design.sum()}, fresh {(~is_design).sum()}", flush=True)

    def report(mask, label, base=None):
        idx = np.where(mask)[0]
        print(f"\n== {label}: n = {len(idx)}" + (f"   (paired against {base})" if base else "   (vs laplace)"), flush=True)
        for k, g in gains.items():
            if base and k == base:
                continue
            ref = gains[base] if base else None
            diffs, w, d, l = [], 0, 0, 0
            for i in idx:
                a = lps[i] + g[i]; b = lps[i] + (ref[i] if ref is not None else 0.0)
                v, *_ = P.dm_contest(a, b); w += v == "A"; l += v == "B"; d += v == "draw"
                diffs.append(float(np.mean(a - b)))
            print(f"  {k:18s} W/D/L {w:4d}/{d:4d}/{l:4d}  median {np.median(diffs):+.4f}  mean {np.mean(diffs):+.4f}", flush=True)

    for m, lab in ((~sticky & ~is_design, "continuous, FRESH"), (~sticky & is_design, "continuous, design"),
                   (sticky & ~is_design, "sticky, FRESH"), (sticky & is_design, "sticky, design")):
        report(m, lab)
    if "R2a bins/lapq" in gains:
        report(~sticky & ~is_design, "continuous, FRESH", base="R2a bins/lapq")
    report(~sticky & ~is_design, "continuous, FRESH", base="PF forest/lap")


if __name__ == "__main__":
    main()
