"""An explicit atom at the repeat (skaters#423 follow-up). A 20-bin warp of laplace cannot express a point mass: it can
multiply the mass laplace puts in the repeat window A = [-delta, delta] by at most B, and on monthly series laplace puts
~0.3% there while repeats happen ~48% of the time. So the predictive here is a mixture

    P(y in A) = pi(x)                                            (the repeat: an atom at a zero change)
    p(y)      = (1 - pi(x)) * p_c(y)          for y outside A    (p_c: the warped laplace with A cut out, renormalised)

pi(x) comes from a gated logistic head: rows with no repeat among the last 128 changes get a constant (their train rate,
~0.1%); the rest get a logistic on the recent repeat history (last change zero, trailing run of zeros, repeat frequency
over 8 / 32 / 128 / all changes, linear and log), laplace's own mass in A, and Timestral's 21 quantiles in laplace's
coordinates; the feature set and L2 are chosen on dev log-loss.

Note the continuous / sticky split is defined on the outcome (a repeat among the scored targets), so on continuous series
any pi > 0 can only lose: the cost there is the price of the atom on series that happen not to repeat. p_c is either laplace itself ("mix-L") or the best warp ("mix-W", the R2a head
fit on atom-randomised PITs, R2a_ar).

Every predictive is scored on the same reference measure (one point for A, Lebesgue elsewhere), per held-out row, as an
increment over laplace:
  log      log P(A) if the change is exactly 0, else the log density; for the warp outside A the proper atom-averaged r
           (warp_atoms_eval). Rows where laplace itself puts < 1e-3 in A carry a delta-dependent term (laplace's mass in A
           scales with delta there), so those rows are reported separately and at delta x 0.1 and x 10.
  crps     on 100 quantile levels, the same grid for every predictive (canonical's Warp-I convention)
  brier    of the repeat event, (P(A) - 1[y = 0])^2, on every row
W/D/L by predictions.dm_contest on the per-row increments; series split continuous / sticky (an exact repeat among the
scored targets), fresh only (not in PT_DESIGN_STORE).

    TS_ARM=weekly WARP_RUNS=... W_TAG=_h1000 W_HIST=1000 PT_DESIGN_STORE=... python benchmarks/warp_atom_mix.py
"""
from __future__ import annotations
import csv
import json
import math
import os
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "src"))
import warp_train as W                              # noqa: E402
import warp_atoms_eval as E                         # noqa: E402
import predictions as P                             # noqa: E402

ARM, TAG, WIN = W.ARM, W.TAG, W.TEST
DESIGN_STORE = os.environ.get("PT_DESIGN_STORE", os.path.join(HERE, "ev_lev", "Views__weekly.csv"))
WARP = os.environ.get("MIX_WARP", "R2a")            # the NN head for the continuous part (with the _ar tag)
MAXS = int(os.environ.get("MIX_MAX", 0))            # cap on held-out series (smoke tests)
NP = 100
PG = (np.arange(NP) + 0.5) / NP
PI_MIN = 1e-5
DMULT = (0.1, 1.0, 10.0)


# ------------------------------------------------------------------ data
def load():
    """Tapes restricted to the Timestral rows, keeping the row index into the clipped change series."""
    series = W.load_tapes(os.path.join(W.RUNS, f"tapes_{ARM}{TAG}.npz"))
    series = W.attach_atoms(series, os.path.join(W.RUNS, f"atoms_{ARM}{TAG}.npz"))
    z = np.load(os.path.join(W.RUNS, f"t5_{ARM}{TAG}.npz"), allow_pickle=False)
    count, sid_all, rows_all, Uq_all = (z[k] for k in ("count", "sid", "rows", "Uq"))
    bounds = np.concatenate([[0], np.cumsum(count)]); pos = {str(s): i for i, s in enumerate(sid_all)}
    corpus = {}
    with open(os.path.join(HERE, "preds", f"_corpus_{ARM}.jsonl")) as fh:
        for line in fh:
            r = json.loads(line); corpus[r["sid"]] = np.asarray(r["ch"][-W.HIST:] if W.HIST else r["ch"], dtype=float)
    out = []
    for s in series:
        if s["sid"] not in pos:
            continue
        a, b = bounds[pos[s["sid"]]], bounds[pos[s["sid"]] + 1]; rows = rows_all[a:b]
        ch = corpus[s["sid"]]
        assert len(ch) - 1 == len(s["u"]), (s["sid"], len(ch), len(s["u"]))
        out.append(dict(sid=s["sid"], side=s["side"], rows=rows, ch=ch, u=s["u"][rows].astype(float), X_lap=s["X"][rows],
                        X_q=np.vectorize(W._z)(Uq_all[a:b]).astype(np.float32),
                        **{k: s[k][rows] for k in ("ua", "ub", "ra", "rb")}))
    return out


def history(ch, rows):
    """Repeat-history features at each row i (data ch[:i+1]); the target is ch[i+1]."""
    z = (ch == 0.0).astype(float); cz = np.concatenate([[0.0], np.cumsum(z)])
    rl = np.zeros(len(ch))
    for i in range(len(ch)):
        rl[i] = (rl[i - 1] + 1 if i else 1) if z[i] else 0
    rows = np.asarray(rows); n = rows + 1
    f = [z[rows], np.log1p(rl[rows])]
    for k in (8, 32, 128):
        lo = np.maximum(n - k, 0); c, m = cz[n] - cz[lo], n - lo
        f += [c / m, np.log((c + 0.5) / (m + 1))]          # the log form lets a linear head go to ~0 with no repeats
    f += [cz[n] / n, np.log((cz[n] + 0.5) / (n + 1)), (cz[n] > 0).astype(float)]
    return np.stack(f, 1)


def lap_mass(s):
    """Laplace's mass in the repeat window as recorded on the atom tape (NaN there = under ATOM_MIN)."""
    m = s["rb"] - s["ra"]
    return np.where(np.isfinite(m), m, 0.0)


FEATS = {
    "H": lambda s, h: h,
    "HL": lambda s, h: np.column_stack([h, np.log(lap_mass(s) + 1e-4), np.isfinite(s["ra"]).astype(float)]),
    "HLQ": lambda s, h: np.column_stack([h, np.log(lap_mass(s) + 1e-4), np.isfinite(s["ra"]).astype(float), s["X_q"]]),
}


def design_matrix(ss, fs):
    X, y = [], []
    for s in ss:
        h = history(s["ch"], s["rows"]); X.append(FEATS[fs](s, h)); y.append(s["ch"][s["rows"] + 1] == 0.0)
    return np.concatenate(X).astype(np.float64), np.concatenate(y).astype(np.float64)


# ------------------------------------------------------------------ the head
def fit_logistic(X, y, l2=1e-3, iters=50):
    """Newton / IRLS on standardised features with an L2 penalty (no intercept penalty)."""
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd]); b = np.zeros(Z.shape[1])
    b[0] = math.log((y.mean() + 1e-6) / (1 - y.mean() + 1e-6))
    R = l2 * len(X) * np.eye(Z.shape[1]); R[0, 0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Z @ b, -35, 35)))
        g = Z.T @ (p - y) + R @ b; H = (Z * (p * (1 - p))[:, None]).T @ Z + R + 1e-9 * np.eye(len(b))
        step = np.linalg.solve(H, g); b -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return dict(mu=mu, sd=sd, b=b)


def _logit_predict(m, X):
    Z = np.column_stack([np.ones(len(X)), (X - m["mu"]) / m["sd"]])
    return 1 / (1 + np.exp(-np.clip(Z @ m["b"], -35, 35)))


QUIET = 6                                           # column of history(): repeats among the last 128 changes (fraction)


def fit_head(X, y, l2):
    """Gated: rows with no repeat among the last 128 changes get a constant (their train rate, ~0.1%); a single
    logistic over all rows cannot get that low without hurting the rest. The others get the logistic."""
    q = X[:, QUIET] == 0
    return dict(const=float((y[q].sum() + 0.5) / (q.sum() + 1)), lr=fit_logistic(X[~q], y[~q], l2=l2))


def predict(m, X):
    q = X[:, QUIET] == 0
    p = np.where(q, m["const"], _logit_predict(m["lr"], X))
    return np.clip(p, PI_MIN, 1 - PI_MIN)


def logloss(p, y):
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


# ------------------------------------------------------------------ predictives on a held-out row
def warp_cdf(w, cum, u):
    B = len(w); k = min(max(int(u * B), 0), B - 1)
    return float(cum[k] + w[k] * (u * B - k))


def warp_uq(w, cum, p):
    """laplace-probability level at which the warped CDF reaches p."""
    B = len(w); k = min(max(int(np.searchsorted(cum, p, side="right")) - 1, 0), B - 1)
    return min(max((k + (p - cum[k]) / max(w[k], 1e-300)) / B, 1e-9), 1 - 1e-9)


def r_avg(w, a, b):
    """average of r = B w over laplace-probability interval [a, b] (the point value if it is degenerate)."""
    B = len(w)
    if b - a < 1e-12:
        return B * w[min(max(int(np.float32(a) * B), 0), B - 1)]
    ov = W.overlap_weights(np.array([a]), np.array([b]), B)[0]
    return B * float(np.dot(w, ov))


def row_scores(D, w, pi, y, delta, uy_int):
    """Per predictive (lap, warp, mixL, mixW): log increment over laplace (per delta multiplier), crps, P(A)."""
    B = len(w); cum = np.concatenate([[0.0], np.cumsum(w)]); wu = np.full(B, 1.0 / B); cu = np.concatenate([[0.0], np.cumsum(wu)])
    out = {}
    rep = y == 0.0
    for mult in DMULT:
        dl = delta * mult
        a, b = min(max(D.cdf(-dl), 0.0), 1.0), min(max(D.cdf(dl), 0.0), 1.0)
        PL = max(b - a, 1e-12)
        PW = max(PL * r_avg(w, a, b), 1e-12)
        if rep:
            inc = dict(warp=math.log(PW / PL), mixL=math.log(pi / PL), mixW=math.log(pi / PL))
        else:
            ua, ub = uy_int
            rw = r_avg(w, ua, ub) if ua is not None else B * w[min(max(int(np.float32(min(max(D.cdf(y), 1e-9), 1 - 1e-9)) * B), 0), B - 1)]
            lw = math.log(max(rw, 1e-300))
            inc = dict(warp=lw, mixL=math.log((1 - pi) / max(1 - PL, 1e-12)), mixW=math.log((1 - pi) / max(1 - PW, 1e-12)) + lw)
        out[mult] = (inc, PL, PW)
    # CRPS on the 100-level grid; the window at delta x 1
    dl = delta
    a, b = min(max(D.cdf(-dl), 0.0), 1.0), min(max(D.cdf(dl), 0.0), 1.0)

    def q_lap(u):
        return D.quantile(min(max(u, 1e-9), 1 - 1e-9))

    def q_mix(wv, cv):
        Fa, Fb = warp_cdf(wv, cv, a), warp_cdf(wv, cv, b); m = min(max(Fb - Fa, 0.0), 1 - 1e-9)
        c0 = (1 - pi) * Fa / (1 - m); qs = []
        for p in PG:
            if c0 <= p < c0 + pi:
                qs.append(0.0); continue
            v = p / (1 - pi) if p < c0 else (p - pi) / (1 - pi)      # level of the continuous part
            t = v * (1 - m); t = t if t < Fa else t + m              # skip the cut-out window
            qs.append(q_lap(warp_uq(wv, cv, min(t, 1 - 1e-9))))
        return np.array(qs)

    def crps(q):
        return float(2.0 * np.mean(((y < q).astype(float) - PG) * (q - y)))

    q_l = np.array([q_lap(p) for p in PG])
    q_w = np.array([q_lap(warp_uq(w, cum, p)) for p in PG])
    out["crps"] = dict(lap=crps(q_l), warp=crps(q_w), mixL=crps(q_mix(wu, cu)), mixW=crps(q_mix(w, cum)))
    return out


# ------------------------------------------------------------------ main
def main():
    t0 = time.time()
    data = load()
    train_all = [s for s in data if s["side"] == "train"]; valid = [s for s in data if s["side"] == "valid"]
    dev = [s for s in train_all if zlib.crc32(s["sid"].encode()) % 5 == 0]
    train = [s for s in train_all if zlib.crc32(s["sid"].encode()) % 5 != 0]
    print(f"[mix] {ARM}: train {len(train)}, dev {len(dev)}, held-out {len(valid)} ({time.time() - t0:.0f}s)", flush=True)

    best = None
    for fs in FEATS:
        Xt, yt = design_matrix(train, fs); Xd, yd = design_matrix(dev, fs)
        for l2 in (1e-4, 1e-3, 1e-2):
            m = fit_head(Xt, yt, l2=l2); ll = logloss(predict(m, Xd), yd)
            print(f"  pi head {fs:4s} l2 {l2:.0e}: dev log-loss {ll:.4f} (repeat rate {yd.mean():.3f}, const "
                  f"{logloss(np.full_like(yd, np.clip(yt.mean(), PI_MIN, 1 - PI_MIN)), yd):.4f})", flush=True)
            if best is None or ll < best[0]:
                best = (ll, fs, l2, m)
    _, FS, L2, HEAD = best
    print(f"  chosen: {FS}, l2 {L2:.0e}", flush=True)

    wh = E.nn_head(WARP, "_ar")
    design = set()
    if os.path.exists(DESIGN_STORE):
        with open(DESIGN_STORE) as fh:
            design = {r["series"] for r in csv.DictReader(fh)}
    fresh = [s for s in valid if s["sid"] not in design]
    if MAXS:
        fresh = fresh[:MAXS]
    print(f"  fresh held-out: {len(fresh)}", flush=True)

    names = ("warp", "mixL", "mixW")
    R = []
    for k, s in enumerate(fresh):
        ch = s["ch"]; n_t = len(ch) - 1; rows = list(range(n_t - WIN, n_t))
        assert list(s["rows"]) == rows
        tp = W.pit_tape(ch, keep=rows); sc = W.running_scale(ch)
        Wb = E.bin_weights_of("nn", wh[0], wh[1], np.concatenate([s["X_lap"], s["X_q"]], 1))
        pi = predict(HEAD, FEATS[FS](s, history(ch, rows)))
        rec = dict(sticky=bool((ch[np.array(rows) + 1] == 0.0).any()), inc={m: {n: [] for n in names} for m in DMULT},
                   crps={n: [] for n in ("lap",) + names}, pa={n: [] for n in ("lap",) + names}, rep=[], latom=[])
        for j, i in enumerate(rows):
            D = tp["dists"][i]; y = ch[i + 1]; delta = W.atom_delta(sc[i])
            ua, ub = (None, None) if not np.isfinite(s["ua"][j]) else (float(s["ua"][j]), float(s["ub"][j]))
            o = row_scores(D, Wb[j], float(pi[j]), y, delta, (ua, ub))
            for mult in DMULT:
                for n in names:
                    rec["inc"][mult][n].append(o[mult][0][n])
            for n in ("lap",) + names:
                rec["crps"][n].append(o["crps"][n])
            PL, PW = o[1.0][1], o[1.0][2]
            for n, v in (("lap", PL), ("warp", PW), ("mixL", pi[j]), ("mixW", pi[j])):
                rec["pa"][n].append(v)
            rec["rep"].append(y == 0.0); rec["latom"].append(PL >= W.ATOM_MIN)
        R.append({k2: v for k2, v in rec.items()})
        if k % 100 == 0:
            print(f"  {k}/{len(fresh)} ({time.time() - t0:.0f}s)", flush=True)

    def dm(incs):
        w = d = l = 0; med = []
        for inc in incs:
            inc = np.asarray(inc, float); inc = inc[np.isfinite(inc)]
            if len(inc) == 0:
                continue
            v, *_ = P.dm_contest(inc, np.zeros_like(inc)); w += v == "A"; l += v == "B"; d += v == "draw"
            med.append(float(np.mean(inc)))
        return f"{w:4d}/{d:4d}/{l:4d}  median {np.median(med):+.4f}" if med else "-"

    for sub in ("sticky", "continuous"):
        S = [r for r in R if r["sticky"] == (sub == "sticky")]
        if not S:
            continue
        print(f"\n== {sub}, FRESH: {len(S)} series", flush=True)
        print("  log score, increment over laplace (delta x 1):", flush=True)
        for n in names:
            print(f"    {n:5s} {dm([r['inc'][1.0][n] for r in S])}", flush=True)
        print("  log score vs warp (R2a_ar):", flush=True)
        for n in ("mixL", "mixW"):
            print(f"    {n:5s} {dm([np.array(r['inc'][1.0][n]) - np.array(r['inc'][1.0]['warp']) for r in S])}", flush=True)
        print("  log score on rows where laplace has an atom at 0 (mass >= 1e-3; delta-insensitive):", flush=True)
        for n in names:
            print(f"    {n:5s} {dm([np.array(r['inc'][1.0][n])[np.array(r['latom'])] for r in S])}", flush=True)
        print("  log score, delta sensitivity (median of series means, vs laplace):", flush=True)
        for n in names:
            print(f"    {n:5s} " + "  ".join(f"x{m:g}: {np.median([np.mean(r['inc'][m][n]) for r in S]):+.4f}" for m in DMULT), flush=True)
        print("  CRPS ratio to laplace (median over series of mean CRPS ratio), and W/D/L on CRPS:", flush=True)
        for n in names:
            ratio = np.median([np.mean(r["crps"][n]) / max(np.mean(r["crps"]["lap"]), 1e-300) for r in S])
            print(f"    {n:5s} ratio {ratio:.4f}  W/D/L {dm([np.array(r['crps']['lap']) - np.array(r['crps'][n]) for r in S])}", flush=True)
        print("  repeat event: P(A) vs 1[y = 0], all rows", flush=True)
        rep = np.concatenate([r["rep"] for r in S]).astype(float)
        for n in ("lap",) + names:
            p = np.concatenate([r["pa"][n] for r in S])
            bins = np.digitize(p, [0.1, 0.3, 0.5, 0.7, 0.9])
            cells = " ".join(f"{p[bins == b].mean():.2f}->{rep[bins == b].mean():.2f}({(bins == b).sum()})" for b in range(6) if (bins == b).sum())
            print(f"    {n:5s} rows {len(p)}  freq {rep.mean():.3f}  mean p {p.mean():.3f}  Brier {np.mean((p - rep) ** 2):.4f}  | {cells}", flush=True)
        print("  Brier W/D/L vs laplace (per-row Brier increments):", flush=True)
        for n in names:
            print(f"    {n:5s} {dm([(np.array(r['pa']['lap']) - np.array(r['rep'], float)) ** 2 - (np.array(r['pa'][n]) - np.array(r['rep'], float)) ** 2 for r in S])}", flush=True)
    print(f"\n[mix] done ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
