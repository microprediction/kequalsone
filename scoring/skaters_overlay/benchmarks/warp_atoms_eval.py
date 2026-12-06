"""The warp at atoms (skaters#423 follow-up): point-PIT heads vs heads fit on PITs randomised over laplace's atom
intervals, scored three ways on the held-out tape rows.

    TS_ARM=weekly WARP_RUNS=... W_TAG=_h1000 W_HIST=1000 python benchmarks/warp_train.py atoms          # atom intervals
    TS_ARM=weekly W_ATOM=rand W_HEADTAG=_ar ... python benchmarks/warp_train.py ladder                   # R0-R2b, randomised
    TS_ARM=weekly ... PT_DESIGN_STORE=<design store> python benchmarks/warp_atoms_eval.py                # this file

Scores, per held-out series (last TEST rows), against laplace:
  point    log r at the realised PIT (the convention so far; arbitrary at an atom: it depends on the width of laplace's
           spike and on which side of a bin edge the PIT falls)
  proper   on atom rows the average of r over the atom's interval = log(P*(atom)/P(atom)); elsewhere log r. A proper
           score for the mixed discrete/continuous measure; it is what WarpDist(atom='avg') writes to the canonical CSV.
  repeat   binary log-likelihood of the event "the change is exactly 0" (a repeat), with P(repeat) = mass laplace puts
           in [-delta, delta] (times the average r over that interval for a warp), on rows where laplace has an atom at 0.
W/D/L by predictions.dm_contest on the per-row increments; split continuous/sticky x design/fresh as warp_pt_r2.py.
Fits PT2/PF2 (lapq features) on randomised PITs and saves them as warp_<arm><tag>_PT2_ar.pkl / _PF2_ar.pkl.
"""
from __future__ import annotations
import csv
import json
import math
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
G = 100


def lapq(s):
    return np.concatenate([s["X_lap"], s["X_q"]], 1)


def atoms_of(ss, nbins):
    u, ua, ub, at, ov = W.atom_arrays(ss, nbins)
    return at, ov


def fit_tree_rand(train, dev, seed=0):
    """PT2 / PF2 on randomised PITs (one uniform draw per atom row), configs scored on dev by the proper score."""
    rng = np.random.default_rng(seed)
    Xt = np.concatenate([lapq(s) for s in train]); Xd = np.concatenate([lapq(s) for s in dev])
    u, ua, ub, at, _ = W.atom_arrays(train)
    Ut = np.where(at, np.where(at, ua, 0) + np.where(at, ub - ua, 0) * rng.random(len(u)), u)
    Ut = np.clip(Ut, 0.0, 1.0 - 1e-9)
    Ud = np.concatenate([s["u"] for s in dev]).astype(float); at_d, ov_d = atoms_of(dev, G)
    best = (-np.inf, None, None, None)
    for min_leaf in (500, 1000, 4000):
        for max_leaves in (256, 1024):
            t0 = time.time()
            T = PW.PartitionTree(min_leaf=min_leaf, max_leaves=max_leaves).fit(Xt, Ut)
            g = {lam: T.log_r_atom(Xd, Ud, ov_d, at_d, lam).mean() for lam in LAMS}; lam = max(g, key=g.get)
            print(f"  [rand] tree {min_leaf:5d}/{max_leaves:4d}: {T.n_leaves:4d} leaves, dev {g[lam]:+.5f} (lambda {lam}) "
                  f"({time.time() - t0:.0f}s)", flush=True)
            if g[lam] > best[0]:
                best = (g[lam], T, lam, (min_leaf, max_leaves))
    g, T, lam_t, cfg = best
    Fo = PW.PartitionForest(n_trees=8, feature_frac=0.6, bootstrap=0.7, min_leaf=cfg[0], max_leaves=cfg[1]).fit(Xt, Ut)
    gf = {lam: Fo.log_r_atom(Xd, Ud, ov_d, at_d, lam).mean() for lam in LAMS}; lam_f = max(gf, key=gf.get)
    print(f"  [rand] best tree {cfg} dev {g:+.5f}; forest dev {gf[lam_f]:+.5f} (lambda {lam_f})", flush=True)
    return (T, lam_t), (Fo, lam_f)


def nn_head(rung, tag):
    import torch
    path = os.path.join(W.HEADS, f"warp_{ARM}{TAG}_{rung}{tag}.pt")
    if not os.path.exists(path):
        return None
    ck = torch.load(path, map_location="cpu", weights_only=False)
    h = W.make_head(ck["n_feat"], hidden=ck["hidden"], nbins=ck["nbins"]); h.load_state_dict(ck["state"]); h.eval()
    return h, ck


def bin_weights_of(kind, m, lam_or_ck, X):
    """(n, B) shrunk bin probabilities and B, for either a partition model or an NN head."""
    if kind == "tree":
        Wb = m.bin_weights(X); lam = lam_or_ck
        return (1.0 - lam) / Wb.shape[1] + lam * Wb
    import torch
    ck = lam_or_ck
    x = torch.from_numpy(np.clip((X - ck["mu"]) / ck["sd"], -6, 6).astype(np.float32))
    with torch.no_grad():
        Wb = torch.softmax(m.logits(x, len(x)), dim=-1).numpy().astype(float)
    a = float(ck["alpha"])
    return (1.0 - a) / Wb.shape[1] + a * Wb


def scores(Wb, u, ua, ub, ra, rb, rep):
    """Per row: point lr, proper lr, and the repeat-event log-lik increment (NaN where laplace has no atom at 0)."""
    B = Wb.shape[1]; n = len(u)
    k = np.clip((u.astype(np.float32).astype(float) * B).astype(int), 0, B - 1)       # the float32 convention of the tapes
    pt = np.log(B * Wb[np.arange(n), k])
    at = np.isfinite(ua)
    ov = W.overlap_weights(np.where(at, ua, 0.0), np.where(at, ub, 0.0), B)
    proper = np.where(at, np.log(np.maximum(B * (Wb * ov).sum(1), 1e-300)), pt)
    has0 = np.isfinite(ra)
    ov0 = W.overlap_weights(np.where(has0, ra, 0.0), np.where(has0, rb, 0.0), B)
    p_lap = np.where(has0, rb - ra, np.nan)
    p_w = np.clip(p_lap * B * (Wb * ov0).sum(1), 1e-12, 1 - 1e-12)
    p_l = np.clip(p_lap, 1e-12, 1 - 1e-12)
    ll_w = np.where(rep, np.log(p_w), np.log1p(-p_w)); ll_l = np.where(rep, np.log(p_l), np.log1p(-p_l))
    return pt, proper, np.where(has0, ll_w - ll_l, np.nan), p_w, p_l


def main():
    series = W.load_tapes(os.path.join(W.RUNS, f"tapes_{ARM}{TAG}.npz"))
    series = W.attach_atoms(series, os.path.join(W.RUNS, f"atoms_{ARM}{TAG}.npz"))
    series = W.with_t5(series, os.path.join(W.RUNS, f"t5_{ARM}{TAG}.npz"))
    train_all = [s for s in series if s["side"] == "train"]; valid = [s for s in series if s["side"] == "valid"]
    dev = [s for s in train_all if zlib.crc32(s["sid"].encode()) % 5 == 0]
    train = [s for s in train_all if zlib.crc32(s["sid"].encode()) % 5 != 0]
    n_at = sum(int(np.isfinite(s["ua"]).sum()) for s in train)
    print(f"[atoms] {ARM}: train {len(train)} series ({n_at} atom rows of {sum(len(s['u']) for s in train)}), "
          f"dev {len(dev)}, held-out {len(valid)}", flush=True)

    (T2r, lt), (F2r, lf) = fit_tree_rand(train, dev)
    for nm, m, lam in (("PT2_ar", T2r, lt), ("PF2_ar", F2r, lf)):
        with open(os.path.join(W.HEADS, f"warp_{ARM}{TAG}_{nm}.pkl"), "wb") as fh:
            pickle.dump(dict(model=m, lam=lam, features="lapq", atom="rand"), fh)

    models = {}
    for tag, label in (("", "point"), ("_ar", "rand")):
        for rung, feats in (("R1", "lap"), ("R2a", "lapq")):
            h = nn_head(rung, tag)
            if h:
                models[f"{rung} [{label}]"] = ("nn", h[0], h[1], feats)
        for nm in ("PT2", "PF2"):
            p = os.path.join(W.HEADS, f"warp_{ARM}{TAG}_{nm}{tag}.pkl")
            if os.path.exists(p):
                d = pickle.load(open(p, "rb")); models[f"{nm} [{label}]"] = ("tree", d["model"], d["lam"], "lapq")

    corpus = {}
    with open(os.path.join(HERE, "preds", f"_corpus_{ARM}.jsonl")) as fh:
        for line in fh:
            r = json.loads(line); corpus[r["sid"]] = np.asarray(r["ch"][-1000:], dtype=float)
    design = set()
    if os.path.exists(DESIGN_STORE):
        with open(DESIGN_STORE) as fh:
            design = {r["series"] for r in csv.DictReader(fh)}
    res = {name: {"point": [], "proper": [], "repeat": [], "pw": [], "pl": [], "rep": []} for name in models}
    sticky, is_design = [], []
    for s in valid:
        y = corpus[s["sid"]][-WIN:]; rep = y == 0.0
        sticky.append(bool(rep.any())); is_design.append(s["sid"] in design)
        Xs = {"lap": s["X_lap"][-WIN:], "lapq": lapq(s)[-WIN:]}
        u, ua, ub, ra, rb = (s[k][-WIN:] for k in ("u", "ua", "ub", "ra", "rb"))
        for name, (kind, m, lc, feats) in models.items():
            Wb = bin_weights_of(kind, m, lc, Xs[feats])
            pt, pr, rp, pw, pl = scores(Wb, u.astype(float), ua, ub, ra, rb, rep)
            R = res[name]; R["point"].append(pt); R["proper"].append(pr); R["repeat"].append(rp)
            R["pw"].append(pw); R["pl"].append(pl); R["rep"].append(rep)
    sticky, is_design = np.array(sticky), np.array(is_design)
    print(f"[atoms] held-out {len(valid)}: sticky {sticky.sum()}, continuous {(~sticky).sum()}; "
          f"design {is_design.sum()}, fresh {(~is_design).sum()}", flush=True)

    def table(mask, label, key):
        idx = np.where(mask)[0]
        print(f"\n== {label}, score '{key}': n = {len(idx)} series (vs laplace)", flush=True)
        for name in models:
            w = d = l = 0; diffs = []
            for i in idx:
                inc = res[name][key][i]
                inc = inc[np.isfinite(inc)]
                if len(inc) == 0:
                    continue
                v, *_ = P.dm_contest(inc, np.zeros_like(inc)); w += v == "A"; l += v == "B"; d += v == "draw"
                diffs.append(float(np.mean(inc)))
            if diffs:
                print(f"  {name:14s} W/D/L {w:4d}/{d:4d}/{l:4d}  median {np.median(diffs):+.4f}  mean {np.mean(diffs):+.4f}"
                      f"  (n {len(diffs)})", flush=True)

    def calibration(mask, label):
        idx = np.where(mask)[0]
        print(f"\n== {label}: repeat-event calibration (rows where laplace has an atom at 0)", flush=True)
        first = next(iter(models))
        pl = np.concatenate([res[first]["pl"][i] for i in idx])
        rep = np.concatenate([res[first]["rep"][i] for i in idx]); ok = np.isfinite(pl)
        rows = [("laplace", pl)] + [(name, np.concatenate([res[name]["pw"][i] for i in idx])) for name in models]
        for lab, p in rows:
            bins = np.digitize(p[ok], [0.1, 0.3, 0.5, 0.7, 0.9])
            cells = " ".join(f"{np.mean(p[ok][bins == b]):.2f}->{np.mean(rep[ok][bins == b]):.2f}({(bins == b).sum()})"
                             for b in range(6) if (bins == b).sum())
            brier = np.mean((p[ok] - rep[ok]) ** 2)
            print(f"  {lab:14s} rows {ok.sum():6d}  repeat freq {rep[ok].mean():.3f}  mean p {p[ok].mean():.3f}  "
                  f"Brier {brier:.4f}  | {cells}", flush=True)

    for m_, lab in ((~sticky & ~is_design, "continuous, FRESH"), (sticky & ~is_design, "sticky, FRESH"),
                    (~sticky & is_design, "continuous, design"), (sticky & is_design, "sticky, design")):
        for key in ("point", "proper") + (("repeat",) if "sticky" in lab else ()):
            table(m_, lab, key)
        if "sticky" in lab:
            calibration(m_, lab)


if __name__ == "__main__":
    main()
