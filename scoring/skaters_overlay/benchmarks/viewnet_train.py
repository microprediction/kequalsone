"""Cache the frozen views' quantiles on TRAIN-family series, then train the ViewNet head (viewnet.py).

    VN_N=600 python benchmarks/viewnet_train.py cache      # -> $VN_RUNS/vn_cache_<tag>.npz   (slow: K forward passes per origin)
    python benchmarks/viewnet_train.py train               # -> benchmarks/vn_heads/vn_<tag>.npz

Rows are (series, origin) pairs from the weekly train families (learned_split), origins sampled uniformly over each series'
history; the head never sees a validation family. Loss: pinball over the 21 levels on the next change in units of the causal scale.
The last layer is zero-initialised, so training starts from the plain consensus and an epoch is kept only if the held-out
(10% of train series) pinball improves on it.
"""
from __future__ import annotations
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import viewnet as V                                           # noqa: E402
from learned_split import split_of                            # noqa: E402

ARM = os.environ.get("VN_ARM", "weekly")
TAG = os.environ.get("VN_TAG", "weekly")
N = int(os.environ.get("VN_N", 600))
PER = int(os.environ.get("VN_PER", 64))
SEED = int(os.environ.get("VN_SEED", 0))
RUNS = os.environ.get("VN_RUNS", os.path.join(HERE, "vn_runs"))
CACHE = os.path.join(RUNS, f"vn_cache_{TAG}.npz")
LV = np.asarray(V.aa.LEVELS21)


def cache():
    os.makedirs(RUNS, exist_ok=True)
    rng = np.random.default_rng(SEED)
    Qs, ys, ss, sides, sids = [], [], [], [], []
    done = 0
    with open(os.path.join(HERE, "preds", f"_corpus_{ARM}.jsonl")) as fh:
        for line in fh:
            r = json.loads(line)
            if split_of(r["sid"]) != "train":
                continue
            ch = [float(v) for v in r["ch"][-V.aa.fs.HIST:]]
            if len(ch) < V.aa.CTX + 80:
                continue
            ts = np.sort(rng.choice(np.arange(V.aa.CTX + 40, len(ch)), size=min(PER, len(ch) - V.aa.CTX - 40), replace=False))
            t0 = time.time()
            Q = V.view_quantiles(ch, ts)
            for q, t in zip(Q, ts):
                s = V.scale_at(ch, int(t))
                if s <= 1e-12:
                    continue
                Qs.append(q); ys.append(ch[int(t)]); ss.append(s); sides.append(V.side_features(ch, int(t), s)); sids.append(done)
            done += 1
            print(f"[vn cache] {done}/{N} {r['sid']} rows={len(ys)} ({time.time() - t0:.1f}s)", flush=True)
            if done % 25 == 0 or done >= N:
                np.savez(CACHE, Q=np.stack(Qs), y=np.array(ys), s=np.array(ss), side=np.stack(sides), sid=np.array(sids), grid=np.array(V.GRID))
            if done >= N:
                break
    np.savez(CACHE, Q=np.stack(Qs), y=np.array(ys), s=np.array(ss), side=np.stack(sides), sid=np.array(sids), grid=np.array(V.GRID))
    print(f"[vn cache] wrote {CACHE}", flush=True)


def pinball(q, y):                                             # q (b, 21), y (b,) in scale units
    import torch
    lv = torch.tensor(LV, dtype=q.dtype)
    e = y[:, None] - q
    return torch.maximum(lv * e, (lv - 1.0) * e).mean()


def train():
    import torch
    torch.manual_seed(SEED)
    z = np.load(CACHE)
    Q, y, s, side, sid, grid = z["Q"], z["y"], z["s"], z["side"], z["sid"], z["grid"]
    K = Q.shape[1]
    cons = Q.mean(axis=1)
    X = np.concatenate([cons / s[:, None], ((Q - cons[:, None]) / s[:, None, None]).reshape(len(y), -1), side], axis=1).astype(np.float32)
    C = (cons / s[:, None]).astype(np.float32)
    Y = np.clip(y / s, -30, 30).astype(np.float32)
    hold = (sid % 10) == 0
    tr, va = ~hold, hold
    f = lambda a: torch.tensor(a)
    Xt, Ct, Yt = f(X[tr]), f(C[tr]), f(Y[tr])
    Xv, Cv, Yv = f(X[va]), f(C[va]), f(Y[va])
    d_in = X.shape[1]
    net = torch.nn.Sequential(torch.nn.Linear(d_in, 128), torch.nn.ReLU(), torch.nn.Linear(128, 128), torch.nn.ReLU(), torch.nn.Linear(128, 21))
    torch.nn.init.zeros_(net[4].weight); torch.nn.init.zeros_(net[4].bias)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    with torch.no_grad():
        base_v = pinball(Cv, Yv).item(); base_t = pinball(Ct, Yt).item()
    print(f"[vn train] rows train {tr.sum()} held-out {va.sum()}  K={K}  plain consensus pinball: train {base_t:.5f} held-out {base_v:.5f}", flush=True)
    best, best_state = base_v, None
    bs = 512
    for ep in range(60):
        perm = torch.randperm(len(Yt))
        net.train()
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            q = torch.sort(Ct[idx] + net(Xt[idx]), dim=1).values
            loss = pinball(q, Yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = pinball(torch.sort(Cv + net(Xv), dim=1).values, Yv).item()
        if v < best - 1e-6:
            best = v; best_state = {k: p.clone() for k, p in net.state_dict().items()}
        if ep % 5 == 0 or v == best:
            print(f"  epoch {ep:2d} held-out pinball {v:.5f} (best {best:.5f}, consensus {base_v:.5f}, {100 * (v / base_v - 1):+.2f}%)", flush=True)
    if best_state is None:
        print("[vn train] no epoch beat the plain consensus on held-out series; saving the zero head (= ViewMean)")
        torch.nn.init.zeros_(net[4].weight); torch.nn.init.zeros_(net[4].bias)
    else:
        net.load_state_dict(best_state)
    out = os.path.join(HERE, "vn_heads"); os.makedirs(out, exist_ok=True)
    sd = {k: v.detach().numpy() for k, v in net.state_dict().items()}
    np.savez(os.path.join(out, f"vn_{TAG}.npz"), W0=sd["0.weight"].T, b0=sd["0.bias"], W1=sd["2.weight"].T, b1=sd["2.bias"],
             W2=sd["4.weight"].T, b2=sd["4.bias"], K=K, grid=grid)
    print(f"[vn train] best held-out {best:.5f} vs consensus {base_v:.5f} ({100 * (best / base_v - 1):+.2f}%); wrote vn_{TAG}.npz", flush=True)


if __name__ == "__main__":
    {"cache": cache, "train": train}[sys.argv[1]]()
