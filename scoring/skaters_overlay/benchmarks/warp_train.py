"""Learn a warp of laplace's probability coordinates (IDEAS.md section 2, STUDIES.md I1).

Laplace issues a predictive CDF F for y_t from data before t. Its probability integral transform
U = F(y_t) is uniform if laplace is calibrated *given what the correction can see*. We learn the
conditional distribution of U given origin-time information, as a density r(u | x) on [0,1]:

    p(y) = p_laplace(y) * r(F_laplace(y) | x)          log p - log p_laplace = log r(U | x)

so every nat gained over laplace is a nat of structure found in laplace's own coordinates. r starts
at 1 (the head's last layer is zero-initialised: it IS laplace at step 0). First version: r is
piecewise constant on B equal-width bins, r(u|x) = B * softmax(head(x))[bin(u)].

The ladder (each rung adds information; the gain at each rung is the held-out mean of log r(U|x)):
    R0  none                      unconditional correction: a learned histogram of laplace's PITs
    R1  laplace state             recent normalised innovations, volatility surprise, predictive shape
    R2  + frozen Timestral state  (not in this file yet)

    python benchmarks/warp_train.py tapes   # laplace's causal forecasts for every series in the corpus -> $WARP_RUNS/tapes_<arm>.npz
    python benchmarks/warp_train.py t5         # Timestral's quantiles-in-laplace-coordinates and decoder state at chosen rows (MPS)
    python benchmarks/warp_train.py ladder     # train R0/R1 on the train families, score on the held-out families

All features at step t use only data before y_t (the predictive Dist at the origin and past PITs).
"""
from __future__ import annotations
import os, sys, math, zlib, statistics, time, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))                  # skaters/benchmarks
SKATERS = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(SKATERS, "src"))
RUNS = os.environ.get("WARP_RUNS", os.path.join(HERE, "warp_runs"))          # tapes and Timestral features (large; not committed)
HEADS = os.environ.get("WARP_HEADS_DIR", os.path.join(HERE, "warp_heads"))    # the trained heads (small), read by warp_arm.py

ARM = os.environ.get("TS_ARM", "weekly")
TAG = os.environ.get("W_TAG", "")                       # suffix on the tapes_*, t5_* and head files (keeps old files)
HIST = int(os.environ.get("W_HIST", 0))                  # clip each series to its last HIST values, as run_arm.py does (0 = no clip)
TEST = int(os.environ.get("FM_TEST", 64))
NBINS = int(os.environ.get("W_BINS", 20))
MAXSERIES = int(os.environ.get("W_MAXSERIES", 0))       # cap on series in the tapes (0 = all), in corpus order
NLAG = 8
FLOOR = -20.0
_ND = statistics.NormalDist()
FEATURES = ([f"z_lag{i}" for i in range(1, NLAG + 1)]
            + ["ewma_z", "ewma_z2", "ewma_z2_slow", "log_std_change", "asym", "tail", "skew_med"])


def _z(u):
    return _ND.inv_cdf(min(max(u, 1e-6), 1 - 1e-6))


def pit_tape(ch, keep=()):
    """Run laplace(1) causally over a change series. Returns dict of arrays aligned to targets y[1:]:
    lp (laplace log density of the realised y, floored at -20), u (PIT), X (origin-time features).
    Row i is the forecast for ch[i+1], issued with data ch[:i+1]. `keep` lists rows whose predictive
    Dist is returned too (out["dists"][row]), for rung 2."""
    from skaters import laplace
    f = laplace(1); st = None
    d, st = f(ch[0], st)
    zs = [0.0] * NLAG; e1 = e2 = e3 = 0.0; prev_ls = None
    LP, U, X = [], [], []; keep = set(keep); dists = {}
    for t in range(1, len(ch)):
        D = d[0]                                           # predictive for y_t, from data before t
        sd = max(D.std, 1e-12); ls = math.log(sd)
        q05, q50, q95 = D.quantile(0.05), D.quantile(0.5), D.quantile(0.95)
        up, dn = max(q95 - q50, 1e-12), max(q50 - q05, 1e-12)
        feats = zs[:NLAG] + [e1, e2, e3,
                             0.0 if prev_ls is None else ls - prev_ls,
                             math.log(up / dn), math.log((q95 - q05) / (2 * 1.645 * sd) + 1e-12),
                             (D.mean - q50) / sd]
        y = ch[t]
        if (t - 1) in keep: dists[t - 1] = D
        lp = D.logpdf(y); lp = lp if math.isfinite(lp) else FLOOR
        u = D.cdf(y)
        LP.append(max(lp, FLOOR)); U.append(min(max(u, 1e-9), 1 - 1e-9)); X.append(feats)
        z = _z(u); zs = [z] + zs[:NLAG - 1]
        e1 = 0.9 * e1 + 0.1 * z; e2 = 0.9 * e2 + 0.1 * z * z; e3 = 0.99 * e3 + 0.01 * z * z
        prev_ls = ls
        d, st = f(y, st)
    out = dict(lp=np.array(LP, np.float32), u=np.array(U, np.float32), X=np.array(X, np.float32))
    if dists: out["dists"] = dists
    return out


# ---------------------------------------------------------------- corpus -> tapes
def build_tapes():
    import learned_split
    path = os.path.join(SKATERS, "benchmarks", "preds", f"_corpus_{ARM}.jsonl")
    out = {"sid": [], "side": [], "lp": [], "u": [], "X": [], "n": []}
    t0 = time.time()
    with open(path) as fh:
        for i, line in enumerate(fh):
            r = json.loads(line); ch = r["ch"][-HIST:] if HIST else r["ch"]
            if len(ch) < TEST + 60 or not all(math.isfinite(v) for v in ch):
                continue
            if MAXSERIES and len(out["sid"]) >= MAXSERIES:
                break
            tp = pit_tape(ch)
            out["sid"].append(r["sid"]); out["side"].append(learned_split.split_of(r["sid"]))
            out["lp"].append(tp["lp"]); out["u"].append(tp["u"]); out["X"].append(tp["X"]); out["n"].append(len(tp["u"]))
            if (i + 1) % 100 == 0:
                print(f"  {i+1} series, {time.time()-t0:.0f}s", flush=True)
    os.makedirs(RUNS, exist_ok=True)
    dest = os.path.join(RUNS, f"tapes_{ARM}{TAG}.npz")
    np.savez_compressed(dest, sid=np.array(out["sid"]), side=np.array(out["side"]), n=np.array(out["n"]),
                        lp=np.concatenate(out["lp"]), u=np.concatenate(out["u"]), X=np.concatenate(out["X"]))
    print(f"saved {dest}: {len(out['sid'])} series, {sum(out['n'])} steps", flush=True)


# ---------------------------------------------------------------- atoms (exact repeats / lattice points)
# laplace puts very narrow components on lattice values (exact repeats), so its CDF is continuous but almost vertical
# there and the PIT of a target on the lattice is a point inside an interval [F(y-), F(y+)] whose width is the atom's
# mass. A density evaluated at that point is close to arbitrary (it depends on the component's width, and on which side
# of a bin edge the PIT falls). The standard treatment: randomise the PIT uniformly over the atom's interval when
# fitting, and score the atom's probability, i.e. the average of r over the interval (the warped density then
# differs from laplace's by log(P*(atom) / P(atom)), a proper score for the mixed discrete/continuous measure).
ATOM_REL = float(os.environ.get("W_ATOM_REL", 1e-6))      # half-width of the atom window, relative to the series scale
ATOM_ABS = float(os.environ.get("W_ATOM_ABS", 1e-7))      # absolute floor on the half-width
ATOM_MIN = float(os.environ.get("W_ATOM_MIN", 1e-3))      # an interval narrower than this is not an atom


def atom_delta(scale):
    return max(ATOM_REL * scale, ATOM_ABS)


def atom_interval(D, y, delta):
    """(a, b): laplace's CDF just below and above y. b - a >= ATOM_MIN marks y as an atom of D."""
    a = min(max(D.cdf(y - delta), 0.0), 1.0); b = min(max(D.cdf(y + delta), 0.0), 1.0)
    return (a, b) if b - a >= ATOM_MIN else (None, None)


def running_scale(ch):
    """Causal scale per row i (data ch[:i+1]): mean |change| so far (0 for an all-zero history)."""
    c = np.abs(np.asarray(ch, dtype=float))
    return np.cumsum(c) / np.arange(1, len(c) + 1)


def atom_tape(ch):
    """Per tape row i (forecast of ch[i+1]): the atom interval of the realised target (ua, ub; NaN if none) and the
    repeat event's interval (ra, rb) = [F(-delta), F(+delta)] around a zero change (NaN if no atom at 0)."""
    from skaters import laplace
    f = laplace(1); st = None
    d, st = f(ch[0], st)
    sc = running_scale(ch)
    UA, UB, RA, RB = [], [], [], []
    for t in range(1, len(ch)):
        D = d[0]; delta = atom_delta(sc[t - 1]); y = ch[t]
        a, b = atom_interval(D, y, delta); UA.append(np.nan if a is None else a); UB.append(np.nan if b is None else b)
        a, b = atom_interval(D, 0.0, delta); RA.append(np.nan if a is None else a); RB.append(np.nan if b is None else b)
        d, st = f(y, st)
    return dict(ua=np.array(UA), ub=np.array(UB), ra=np.array(RA), rb=np.array(RB))


def build_atoms():
    """atoms_<arm><tag>.npz, row-aligned with the tapes (same series, same order)."""
    tapes = load_tapes(os.path.join(RUNS, f"tapes_{ARM}{TAG}.npz"))
    chs = {}
    with open(os.path.join(SKATERS, "benchmarks", "preds", f"_corpus_{ARM}.jsonl")) as fh:
        for line in fh:
            r = json.loads(line); chs[r["sid"]] = r["ch"][-HIST:] if HIST else r["ch"]
    out = {k: [] for k in ("ua", "ub", "ra", "rb")}; t0 = time.time()
    for k, tp in enumerate(tapes):
        at = atom_tape(chs[tp["sid"]])
        assert len(at["ua"]) == len(tp["u"]), tp["sid"]
        for key in out: out[key].append(at[key])
        if (k + 1) % 100 == 0: print(f"  {k+1}/{len(tapes)} series, {time.time()-t0:.0f}s", flush=True)
    dest = os.path.join(RUNS, f"atoms_{ARM}{TAG}.npz")
    np.savez_compressed(dest, **{k: np.concatenate(v) for k, v in out.items()})
    n_at = int(np.isfinite(np.concatenate(out["ua"])).sum())
    print(f"saved {dest}: {n_at} atom rows of {sum(len(v) for v in out['ua'])}", flush=True)


def attach_atoms(series, path):
    """Add ua, ub, ra, rb to each tape series (as loaded by load_tapes, before with_t5)."""
    z = np.load(path); ua, ub, ra, rb = z["ua"], z["ub"], z["ra"], z["rb"]; pos = 0
    for s in series:
        n = len(s["u"]); s.update(ua=ua[pos:pos + n], ub=ub[pos:pos + n], ra=ra[pos:pos + n], rb=rb[pos:pos + n]); pos += n
    assert pos == len(ua), "atoms file does not match the tapes"
    return series


def overlap_weights(ua, ub, nbins):
    """(n, nbins): fraction of [ua, ub] in each bin (rows with no atom: NaN in ua -> all zeros)."""
    e = np.arange(nbins + 1) / nbins
    lo = np.maximum(ua[:, None], e[None, :-1]); hi = np.minimum(ub[:, None], e[None, 1:])
    ov = np.clip(hi - lo, 0.0, None)
    ov = np.where(np.isfinite(ov), ov, 0.0)
    return ov / np.maximum(ov.sum(1, keepdims=True), 1e-300)


def load_tapes(path):
    z = np.load(path, allow_pickle=False)
    # read each array ONCE: indexing an NpzFile inside the loop re-reads (and re-decompresses) the whole
    # array every time, and each slice then keeps that full copy alive (1,591 x 170 MB = the OOM kill)
    sids, sides, n, lp, u, X = (z[k] for k in ("sid", "side", "n", "lp", "u", "X"))
    bounds = np.concatenate([[0], np.cumsum(n)])
    series = []
    for i, sid in enumerate(sids):
        s, e = bounds[i], bounds[i + 1]
        series.append(dict(sid=str(sid), side=str(sides[i]), lp=lp[s:e], u=u[s:e], X=X[s:e]))
    return series


# ---------------------------------------------------------------- the warp head
def make_head(n_feat, hidden=32, nbins=NBINS):
    import torch, torch.nn as nn
    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = nn.Parameter(torch.zeros(nbins))                 # R0: unconditional histogram
            self.net = None
            if n_feat:
                self.net = nn.Sequential(nn.Linear(n_feat, hidden), nn.SiLU(), nn.Linear(hidden, nbins))
                nn.init.zeros_(self.net[2].weight); nn.init.zeros_(self.net[2].bias)   # starts as laplace
        def logits(self, x, n):
            lg = self.bias.expand(n, -1)
            return lg + self.net(x) if self.net is not None else lg
        def log_r(self, x, u, alpha=1.0):
            """log r(u | x) = log(nbins * softmax(logits)[bin(u)]); with alpha < 1, the shrunk density
            (1 - alpha) + alpha * r, which is never below log(1 - alpha) (laplace at worst, with a rent)."""
            b = torch.clamp((u * nbins).long(), 0, nbins - 1)
            lr_ = math.log(nbins) + torch.log_softmax(self.logits(x, u.shape[0]), dim=-1).gather(1, b[:, None])[:, 0]
            if alpha >= 1.0: return lr_
            return torch.logaddexp(lr_ + math.log(max(alpha, 1e-12)), torch.full_like(lr_, math.log(max(1 - alpha, 1e-12)))) if alpha > 0 else torch.zeros_like(lr_)
        def log_r_atom(self, x, u, ov, is_atom, alpha=1.0):
            """As log_r, but on atom rows the average of r over the atom's interval (ov: per-bin overlap fractions,
            rows summing to 1): log(P*(atom) / P(atom)). Non-atom rows: r at u."""
            ls = torch.log_softmax(self.logits(x, u.shape[0]), dim=-1)
            b = torch.clamp((u * nbins).long(), 0, nbins - 1)
            pt = ls.gather(1, b[:, None])[:, 0]
            at = torch.logsumexp(ls + torch.log(ov.clamp_min(1e-300)), dim=-1)
            lr_ = math.log(nbins) + torch.where(is_atom, at, pt)
            if alpha >= 1.0: return lr_
            return torch.logaddexp(lr_ + math.log(max(alpha, 1e-12)), torch.full_like(lr_, math.log(max(1 - alpha, 1e-12)))) if alpha > 0 else torch.zeros_like(lr_)
    return Head()


ATOM_MODE = os.environ.get("W_ATOM", "")          # "rand": fit on PITs randomised over atom intervals, score atoms by P*/P
HEADTAG = os.environ.get("W_HEADTAG", "")         # appended to saved head names (keeps the point-PIT heads intact)


def atom_arrays(ss, nbins=None):
    """Concatenated (u, ua, ub, is_atom, ov) for a list of series that carry ua/ub; ov is None unless nbins is given."""
    u = np.concatenate([s["u"] for s in ss]).astype(np.float64)
    ua = np.concatenate([s["ua"] for s in ss]); ub = np.concatenate([s["ub"] for s in ss])
    is_atom = np.isfinite(ua)
    ov = overlap_weights(np.where(is_atom, ua, 0.0), np.where(is_atom, ub, 0.0), nbins) if nbins else None
    return u, ua, ub, is_atom, ov


def standardise(Xs):
    allx = np.concatenate(Xs); mu = allx.mean(0); sd = allx.std(0) + 1e-6
    return mu, sd


def fit(train, dev, rung, steps=4000, batch=4096, lr=2e-3, seed=0, wd=1e-4, log=None, hidden=32, l2=1e-2):
    import torch
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    use_x = rung >= 1
    Xt = np.concatenate([s["X"] for s in train]); Ut = np.concatenate([s["u"] for s in train])
    Xd = np.concatenate([s["X"] for s in dev]); Ud = np.concatenate([s["u"] for s in dev])
    mu, sd = standardise([Xt]) if use_x else (np.zeros(Xt.shape[1], np.float32), np.ones(Xt.shape[1], np.float32))
    norm = lambda X: torch.from_numpy(np.clip((X - mu) / sd, -6, 6).astype(np.float32))
    xt, ut, xd, ud = norm(Xt), torch.from_numpy(Ut), norm(Xd), torch.from_numpy(Ud)
    head = make_head(Xt.shape[1] if use_x else 0, hidden=hidden)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    rand = ATOM_MODE == "rand"
    if rand:                                    # train targets: u redrawn uniformly over the atom interval each batch
        _, ua_t, ub_t, at_t, _ = atom_arrays(train)
        ua_t, wd_t = np.where(at_t, ua_t, 0.0), np.where(at_t, ub_t - ua_t, 0.0)
        _, _, _, at_d, ov_d = atom_arrays(dev, NBINS)
        at_d, ov_d = torch.from_numpy(at_d), torch.from_numpy(ov_d.astype(np.float32))
        dev_gain = lambda a=1.0: head.log_r_atom(xd, ud, ov_d, at_d, alpha=a)  # dev: the proper (atom-averaged) score
    else:
        dev_gain = lambda a=1.0: head.log_r(xd, ud, alpha=a)
    with torch.no_grad():
        best = float(dev_gain().mean())                                          # step 0: the identity, laplace itself
    best_state, bad = {k: v.clone() for k, v in head.state_dict().items()}, 0
    for step in range(1, steps + 1):
        ii = rng.integers(0, len(ut), batch); i = torch.from_numpy(ii)
        lg = head.logits(xt[i], batch)
        pen = l2 * (lg ** 2).mean()                                              # keeps densities from going extreme
        if rand:
            ub_ = np.where(at_t[ii], ua_t[ii] + wd_t[ii] * rng.random(batch), Ut[ii])
            u_b = torch.from_numpy(np.clip(ub_, 0.0, 1.0 - 1e-9).astype(np.float32))
        else:
            u_b = ut[i]
        loss = -head.log_r(xt[i], u_b).mean() + pen
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 25 == 0:
            with torch.no_grad():
                g = float(dev_gain().mean())
            if log: log(f"    rung {rung} step {step}: train gain {-float(loss):+.5f}  dev gain {g:+.5f}")
            if g > best + 1e-6: best, best_state, bad = g, {k: v.clone() for k, v in head.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 12: break
    head.load_state_dict(best_state)
    alpha, ba = 0.0, 0.0                                                         # shrinkage chosen on the dev slice
    with torch.no_grad():
        for a_ in (0.25, 0.5, 0.75, 1.0):
            g = float(dev_gain(a_).mean())
            if g > ba + 1e-6: alpha, ba = a_, g
    head.alpha = alpha
    return head, (mu, sd), ba


def per_series_gain(head, norm, series, window=TEST, use_x=True):
    """Held-out: log r(U|x) on each series' last `window` targets, plus the laplace baseline log score."""
    import torch
    mu, sd = norm; rows = []
    for s in series:
        x = torch.from_numpy(np.clip((s["X"][-window:] - mu) / sd, -6, 6).astype(np.float32))
        u = torch.from_numpy(s["u"][-window:])
        with torch.no_grad():
            if "ua" in s:                                                        # proper score at atoms: log P*/P
                _, _, _, at, ov = atom_arrays([dict(u=s["u"][-window:], ua=s["ua"][-window:], ub=s["ub"][-window:])],
                                              head.bias.shape[0])
                lr_ = head.log_r_atom(x, u, torch.from_numpy(ov.astype(np.float32)), torch.from_numpy(at),
                                      alpha=getattr(head, 'alpha', 1.0)).numpy()
            else:
                lr_ = head.log_r(x, u, alpha=getattr(head, 'alpha', 1.0)).numpy()
        rows.append((s["sid"], s["lp"][-window:], lr_))
    return rows


# ---------------------------------------------------------------- rung 2: Timestral's side
CTX = int(os.environ.get("TS_CTX", 128))
STRIDE = int(os.environ.get("W_STRIDE", 4))
TS_SIZE = os.environ.get("TS_SIZE", "28M")
LEVELS21 = [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99]


def t5_rows(n_targets, side):
    """Tape rows that get Timestral features: the last TEST rows of held-out series (the scored window),
    every STRIDE-th row (from row 40, so contexts are not tiny) of the rest."""
    if side == "valid":
        return list(range(n_targets - TEST, n_targets))
    return list(range(n_targets - 1, 39, -STRIDE))[::-1]


def timestral_features(model, device, ch, dists, rows, batch=64):
    """For tape rows, Timestral's frozen view of the same forecast: its 21 quantiles mapped through
    laplace's CDF (Uq: where Timestral's opinion sits in laplace's coordinates), and its decoder
    state at the forecast query (H, the input to its quantile head). Context for row i is ch[:i+1]."""
    import torch
    captured = []
    hook = model.head.register_forward_pre_hook(lambda m, args: captured.append(args[0].detach().float().cpu()))
    Uq, H = [], []
    try:
        for s0 in range(0, len(rows), batch):
            rr = rows[s0:s0 + batch]
            X = np.zeros((len(rr), CTX), np.float32); M = np.zeros((len(rr), CTX), bool); S = np.zeros(len(rr), np.float32)
            for j, i in enumerate(rr):
                c = np.asarray(ch[max(0, i + 1 - CTX):i + 1], np.float32)
                sc = float(c.std()); sc = sc if sc > 1e-12 else (float(np.abs(c).mean()) or 1.0)
                X[j, CTX - len(c):] = c / sc; M[j, CTX - len(c):] = True; S[j] = sc
            captured.clear()
            with torch.no_grad():
                q = model.predict_block(torch.from_numpy(X).to(device), torch.from_numpy(M).to(device),
                                        torch.arange(len(rr), device=device), 1)[:, 0, :].float().cpu().numpy() * S[:, None]
            H.append(captured[-1][:, 0, :].numpy().astype(np.float16))
            for j, i in enumerate(rr):
                D = dists[i]; Uq.append([min(max(D.cdf(float(v)), 1e-6), 1 - 1e-6) for v in q[j]])
    finally:
        hook.remove()
    return np.array(Uq, np.float32), np.concatenate(H)


def device():
    import torch
    return os.environ.get("TS_DEVICE", "mps" if torch.backends.mps.is_available() else "cpu")


def load_timestral(ckpt=""):
    """The frozen Timestral the features come from: the released checkpoint of TS_SIZE (default 28M, at the
    revision pinned in arm_adapters), or a fine-tuned checkpoint directory. Returns (model, device)."""
    import timestral.scaler as _TS
    if not getattr(_TS, "_warp_cpu_stats", False):
        # MPS has no float64 and the causal scaler accumulates in float64; it only touches the inputs
        # (no gradient flows through it), so run just that step on the CPU.
        _orig = _TS.compute_causal_statistics
        def _cpu_stats(data, obs, *a, **k):
            mean, scale = _orig(data.cpu(), obs.cpu(), *a, **k)
            return mean.to(data.device), scale.to(data.device)
        _TS.compute_causal_statistics = _cpu_stats; _TS._warp_cpu_stats = True
    from timestral.loading import load_model
    import arm_adapters as aa
    dev = device()
    if ckpt:
        model = load_model(ckpt, device="cpu")
    else:
        model = load_model(f"mistralai/Timestral-{TS_SIZE}", device="cpu", revision=aa.TIMESTRAL_REVISIONS[TS_SIZE])
    return model.to(dev).eval(), dev


def build_t5():
    ckpt = os.environ.get("TS_CKPT", "")                       # a fine-tuned checkpoint directory; default: the released model
    model, dev = load_timestral(ckpt)
    print(f"timestral features from {ckpt or 'the released checkpoint'} on {dev}", flush=True)
    tapes = load_tapes(os.path.join(RUNS, f"tapes_{ARM}{TAG}.npz"))
    chs = {}
    with open(os.path.join(SKATERS, "benchmarks", "preds", f"_corpus_{ARM}.jsonl")) as fh:
        for line in fh:
            r = json.loads(line); chs[r["sid"]] = r["ch"][-HIST:] if HIST else r["ch"]
    out = dict(sid=[], rows=[], count=[], Uq=[], H=[]); t0 = time.time()
    for k, tp in enumerate(tapes):
        ch = chs[tp["sid"]]; n_t = len(tp["u"]); rows = t5_rows(n_t, tp["side"])
        again = pit_tape(ch, keep=rows)
        assert np.array_equal(again["u"], tp["u"]), f"tape for {tp['sid']} changed since it was built"
        Uq, H = timestral_features(model, dev, ch, again["dists"], rows)
        out["sid"].append(tp["sid"]); out["rows"].append(np.array(rows, np.int32)); out["count"].append(len(rows))
        out["Uq"].append(Uq); out["H"].append(H)
        if (k + 1) % 50 == 0: print(f"  {k+1}/{len(tapes)} series, {time.time()-t0:.0f}s", flush=True)
    dest = os.path.join(RUNS, f"t5_{ARM}{TAG}.npz")
    np.savez_compressed(dest, sid=np.array(out["sid"]), count=np.array(out["count"]), rows=np.concatenate(out["rows"]),
                        Uq=np.concatenate(out["Uq"]), H=np.concatenate(out["H"]))
    print(f"saved {dest}", flush=True)


def with_t5(series, t5_path):
    """Per series: the tape restricted to the rows that have Timestral features, with the feature
    blocks attached (X_lap, X_q = z-scores of Uq, X_h = decoder state)."""
    z = np.load(t5_path, allow_pickle=False); count, sid_all, rows_all, Uq_all, H_all = (z[k] for k in ("count", "sid", "rows", "Uq", "H"))
    bounds = np.concatenate([[0], np.cumsum(count)])        # arrays read once, not per series (see load_tapes)
    pos = {str(s): i for i, s in enumerate(sid_all)}; out = []
    for s in series:
        if s["sid"] not in pos: continue
        a, b = bounds[pos[s["sid"]]], bounds[pos[s["sid"]] + 1]; rows = rows_all[a:b]
        zq = np.vectorize(_z)(Uq_all[a:b]).astype(np.float32)
        out.append(dict(sid=s["sid"], side=s["side"], lp=s["lp"][rows], u=s["u"][rows],
                        X_lap=s["X"][rows], X_q=zq, X_h=H_all[a:b].astype(np.float32),
                        **{k: s[k][rows] for k in ("ua", "ub", "ra", "rb") if k in s}))
    return out


def ladder():
    import predictions as P
    series = load_tapes(os.path.join(RUNS, f"tapes_{ARM}{TAG}.npz"))
    if ATOM_MODE == "rand":
        series = attach_atoms(series, os.path.join(RUNS, f"atoms_{ARM}{TAG}.npz"))
    t5 = os.path.join(RUNS, f"t5_{ARM}{TAG}.npz"); have_t5 = os.path.exists(t5)
    if have_t5:
        series = with_t5(series, t5)
    else:
        for s in series: s["X_lap"] = s["X"]
    rungs = [("R0 unconditional", 0, None, 32), ("R1 + laplace state", 1, ("X_lap",), 32)]
    if have_t5:
        rungs += [("R2a + Timestral quantiles in laplace coords", 1, ("X_lap", "X_q"), 32),
                  ("R2b + Timestral decoder state", 1, ("X_lap", "X_q", "X_h"), 64)]
    train_all = [s for s in series if s["side"] == "train"]; valid = [s for s in series if s["side"] == "valid"]
    dev = [s for s in train_all if zlib.crc32(s["sid"].encode()) % 5 == 0]
    train = [s for s in train_all if zlib.crc32(s["sid"].encode()) % 5 != 0]
    print(f"[{ARM}] train {len(train)}, dev {len(dev)}, held-out {len(valid)} series; "
          f"{'rows with Timestral features only' if have_t5 else 'all tape rows'}; bins {NBINS}", flush=True)
    rng = np.random.default_rng(0); out = {}
    for name, rung, blocks, hidden in rungs:
        def view(ss):
            return [dict(s, X=np.concatenate([s[b] for b in blocks], 1) if blocks else s["X_lap"]) for s in ss]
        tr, dv, va = view(train), view(dev), view(valid)
        head, norm, best_dev = fit(tr, dv, rung, hidden=hidden)
        import torch
        os.makedirs(HEADS, exist_ok=True)
        torch.save(dict(state=head.state_dict(), mu=norm[0], sd=norm[1], alpha=head.alpha, blocks=blocks, hidden=hidden,
                        n_feat=tr[0]["X"].shape[1] if rung >= 1 else 0, nbins=NBINS, dev=best_dev),
                   os.path.join(HEADS, f"warp_{ARM}{TAG}_{name.split()[0]}{HEADTAG}.pt"))    # read by the canonical arm (warp_arm.py)
        rows = per_series_gain(head, norm, va)
        gains = np.array([float(np.mean(r[2])) for r in rows]); w = d = l = 0
        for sid, lp, lr_ in rows:
            v, *_ = P.dm_contest(lp + lr_, lp); w += v == "A"; l += v == "B"; d += v == "draw"
        boots = [np.median(rng.choice(gains, len(gains))) for _ in range(1000)]
        out[name] = dict(dev=best_dev, med=float(np.median(gains)), mean=float(gains.mean()),
                         lo=float(np.percentile(boots, 2.5)), hi=float(np.percentile(boots, 97.5)), w=w, d=d, l=l)
        print(f"{name:46s} alpha {head.alpha:.2f} dev {best_dev:+.5f} | held-out n={len(gains)} W/D/L {w}/{d}/{l} "
              f"median {np.median(gains):+.4f} [{out[name]['lo']:+.4f},{out[name]['hi']:+.4f}] mean {gains.mean():+.4f} nats vs laplace", flush=True)
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"tapes": build_tapes, "t5": build_t5, "atoms": build_atoms, "ladder": ladder}.get(cmd, lambda: sys.exit(__doc__))()
