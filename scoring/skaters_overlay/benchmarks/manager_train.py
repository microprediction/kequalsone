"""Train the learned portfolio manager (manager_arm.py) from the stored per-step predictions of its experts.

Needs only what the canonical store already holds for each expert and step: logpdf, the predictive median and std (the pooled
log score of a mixture is log sum_j w_j exp(lp_j), so no density has to be rebuilt) and the series itself for the side channels.
Trains on the valid-family half "A" (minus a family-level dev slice for early stopping); half "B" is never touched here.
This prints training/dev losses only; the arm is scored through run_arm.py and summarize_canonical.py (CANON_HALF=B).

    PYTHONPATH=src:benchmarks python benchmarks/manager_train.py
    env: MGR_STORE (benchmarks/preds_warp), MGR_OUT (benchmarks/mgr_heads/mgr_weekly.npz), MGR_CORPUS (weekly)
         MGR_EXPERTS  "method=file,method=file,..." (file name in MGR_STORE, {C} = corpus); first is the reference (laplace).
                      Default: laplace, Timestral-28M-ft(best)(q21)+rep, Warp-R2b. K = number of experts.
"""
from __future__ import annotations
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import manager_arm as M  # noqa: E402
import predictions       # noqa: E402
from learned_split import split_of  # noqa: E402

STORE = os.environ.get("MGR_STORE", os.path.join(HERE, "preds_warp"))
CORPUS = os.environ.get("MGR_CORPUS", "weekly")
OUT = os.environ.get("MGR_OUT", os.path.join(HERE, "mgr_heads", f"mgr_{CORPUS}.npz"))
TEST = 64
EXPERTS = [("laplace", f"laplace__{CORPUS}.csv"),
           ("Timestral-28M-ft(best)(q21)+rep", f"Timestral-28M-ft(best)(q21)+rep__{CORPUS}.csv"),
           ("Warp-R2b", f"Warp__{CORPUS}.csv")]
if os.environ.get("MGR_EXPERTS"):
    EXPERTS = [(a.split("=")[0], a.split("=", 1)[1].replace("{C}", CORPUS)) for a in os.environ["MGR_EXPERTS"].split(",")]
KX = len(EXPERTS)


def build():
    L = [predictions.load(os.path.join(STORE, f)) for _m, f in EXPERTS]
    chs = {}
    with open(os.path.join(HERE, "preds", f"_corpus_{CORPUS}.jsonl")) as fh:
        for line in fh:
            r = json.loads(line)
            chs[r["sid"]] = r["ch"][-1000:]
    rows = {}
    for (sid, m0) in L[0]:
        if split_of(sid) != "valid":
            continue
        d = [L[j].get((sid, EXPERTS[j][0])) for j in range(KX)]
        if any(x is None for x in d) or sid not in chs or len({len(x["logpdf"]) for x in d}) != 1:
            continue
        rows[sid] = _series_rows(d, chs[sid])
    return rows


def _series_rows(d, ch):
    start = len(ch) - TEST
    ew = [0.0] * (KX - 1)
    X, LP = [], []
    for i in range(len(d[0]["logpdf"])):
        hist = [float(v) for v in ch[max(0, start + i - M.WIN):start + i]]
        q50 = [float(x["q50"][i]) for x in d]
        std = [float(x["std"][i]) for x in d]
        X.append(M.step_feats(hist, q50, std, ew))
        lp = [min(max(float(x["logpdf"][i]), -20.0), 20.0) for x in d]
        LP.append(lp)
        ew = M.update_ew(ew, lp)
    return np.array(X, np.float32), np.array(LP, np.float32)


EXTRA = [c for c in os.environ.get("MGR_EXTRA", "").split(",") if c]       # e.g. gifttrain,synth (preds_mgr2/Experts__<c>.csv)


def build_extra(name):
    L = predictions.load(os.path.join(os.environ.get("MGR_STORE2", os.path.join(HERE, "preds_mgr2")), f"Experts__{name}.csv"))
    chs = {}
    with open(os.path.join(HERE, "preds", f"_corpus_{name}.jsonl")) as fh:
        for line in fh:
            r = json.loads(line)
            chs[r["sid"]] = r["ch"][-1000:]
    rows = {}
    for (sid, m) in L:
        if m != EXPERTS[0][0]:
            continue
        d = [L.get((sid, e[0])) for e in EXPERTS]
        if any(x is None for x in d) or sid not in chs or len({len(x["logpdf"]) for x in d}) != 1:
            continue
        rows[sid] = _series_rows(d, chs[sid])
    return rows


def extra_dev(name, sid):
    """dev slice of an extra source, held out by whole dataset (gift) or by seed index (synthetic)."""
    import zlib
    if name.startswith("gift"):
        return zlib.crc32(sid.split("/")[0].encode()) % 5 == 1
    return int(sid.rsplit("-", 1)[1]) % 5 == 0


def main():
    import torch
    torch.manual_seed(0)
    rows = build()
    A = {s: v for s, v in rows.items() if M.half_of(s) == "A"}
    import zlib, fred_universe as fu
    fams = {}
    for s_ in A:
        fams.setdefault(fu.family(s_), []).append(s_)
    dev_ids = set()                                  # whole families, in CRC order, until ~20% of half A's series
    for fam in sorted(fams, key=lambda k: zlib.crc32((k + "|dev").encode())):
        if len(dev_ids) >= 0.2 * len(A):
            break
        dev_ids.update(fams[fam])
    tr = {s: v for s, v in A.items() if s not in dev_ids}
    dv = {s: v for s, v in A.items() if s in dev_ids}
    for nm in EXTRA:
        for sid, v in build_extra(nm).items():
            (dv if extra_dev(nm, sid) else tr)[f"{nm}:{sid}"] = v
    print(f"with extras {EXTRA}: train {len(tr)}, dev {len(dv)} series")
    print(f"valid series {len(rows)}; half A {len(A)} (train {len(tr)}, dev {len(dv)}); half B {len(rows) - len(A)} untouched")
    cat = lambda D: (np.concatenate([v[0] for v in D.values()]), np.concatenate([v[1] for v in D.values()]))
    Xtr, Ltr = cat(tr); Xdv, Ldv = cat(dv)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    f = lambda X: torch.from_numpy(np.clip((X - mu) / sd, -6, 6).astype(np.float32))
    xt, lt, xd, ld = f(Xtr), torch.from_numpy(Ltr), f(Xdv), torch.from_numpy(Ldv)
    H = 16
    net = torch.nn.Sequential(torch.nn.Linear(M.feat_dim(KX), H), torch.nn.Tanh(), torch.nn.Linear(H, KX))
    torch.nn.init.zeros_(net[2].weight); torch.nn.init.zeros_(net[2].bias)     # start at the equal-weight pool

    def loss(x, lp):
        w = M.EPS_W + (1 - KX * M.EPS_W) * torch.softmax(net(x), -1)
        return -torch.logsumexp(torch.log(w) + lp, -1).mean()

    eq = -torch.logsumexp(torch.log(torch.full((KX,), 1.0 / KX)) + ld, -1).mean().item()
    best_const = float("nan") if KX != 3 else min(-torch.logsumexp(torch.log(torch.tensor(w)) + ld, -1).mean().item()
                     for w in [[a, b, 1 - a - b] for a in np.linspace(0.02, 0.96, 24) for b in np.linspace(0.02, 0.96, 24) if a + b <= 0.98])
    print(f"dev loss: equal-weight pool {eq:.4f}, best constant weights {best_const:.4f}, laplace alone {-ld[:, 0].mean():.4f}, "
          + ", ".join(f"{EXPERTS[j][0]} alone {-ld[:, j].mean():.4f}" for j in range(1, KX)))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-3)
    best, state, bad = 1e9, None, 0
    for ep in range(600):
        opt.zero_grad(); l = loss(xt, lt); l.backward(); opt.step()
        with torch.no_grad():
            d = loss(xd, ld).item()
        if d < best - 1e-5:
            best, bad, state = d, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
        if ep % 50 == 0:
            print(f"ep {ep:3d} train {l.item():.4f} dev {d:.4f}")
        if bad >= 40:
            break
    net.load_state_dict(state)
    print(f"best dev loss {best:.4f}")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez(OUT, W1=net[0].weight.detach().numpy().T, b1=net[0].bias.detach().numpy(),
             W2=net[2].weight.detach().numpy().T, b2=net[2].bias.detach().numpy(), mu=mu, sd=sd)
    print("saved", OUT)


if __name__ == "__main__":
    main()
