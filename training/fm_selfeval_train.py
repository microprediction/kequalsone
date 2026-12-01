"""Train the self-evaluation corrector on the frozen foundation model's cached forecasts (training/fm_cache.py).

    SKATERS=~/skaters python training/fm_selfeval_train.py          # -> runs/fmse/<tag>/corr.pt, log.json

A window is (series, position t): the model's cached forecasts for positions t-P .. t (P = 128 in-window, teacher forced) and the
changes ch[t-L:t]; target ch[t]. Only the corrector (a few thousand parameters) is trained; loss: pinball on the next change in
units of the context RMS. Dev: 10% of the series by family (whole families, none bigger than 5% of the series). Reported both as
means and as the paired per-window comparison against the uncorrected model (median difference, share of windows better).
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
sys.path.insert(0, os.path.join(HERE, "..", "src")); sys.path.insert(0, os.path.join(SK, "benchmarks")); sys.path.insert(0, os.path.join(SK, "src"))
import kequalsone.online as O                              # noqa: E402
import kequalsone.palindrome as P                          # noqa: E402
import fred_universe as fu                                 # noqa: E402

CACHE = os.environ.get("FMSE_CACHE", os.path.join(HERE, "runs", "fm_cache", "timestral28M_weekly_train.npz"))
TAG = os.environ.get("FMSE_TAG", "timestral28_weekly")
PIN, CTX = int(os.environ.get("FMSE_P", 128)), 128
L = int(os.environ.get("FMSE_L", 256))
STEPS, BATCH, LR = int(os.environ.get("FMSE_STEPS", 3000)), int(os.environ.get("FMSE_BATCH", 256)), float(os.environ.get("FMSE_LR", 1e-3))
EVAL_EVERY, SEED = int(os.environ.get("FMSE_EVAL", 100)), int(os.environ.get("FMSE_SEED", 0))
OUT = os.path.join(HERE, "runs", "fmse", TAG)
LOSS = os.environ.get("FMSE_LOSS", "pinball")    # pinball | nll (log density under the canonical reconstruction) | mix
torch.set_num_threads(int(os.environ.get("FMSE_THREADS", 6)))


class Data:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.q, self.y, self.sid, self.pos = z["q"].astype(np.float64), z["y"], z["sid"], z["pos"]
        self.ch, self.off, self.names = z["ch"], z["off"], [str(n) for n in z["names"]]
        self.row = {}                                                       # (series, position) -> cache row
        for i, (k, t) in enumerate(zip(self.sid, self.pos)):
            self.row[(int(k), int(t))] = i
        # candidate windows: positions with P cached forecasts before them and L changes before them
        first = {}
        for k, t in zip(self.sid, self.pos):
            first[int(k)] = min(first.get(int(k), 10 ** 9), int(t))
        self.cands = {}
        for k in first:
            n = self.off[k + 1] - self.off[k]
            lo = max(first[k] + PIN, L)
            if lo < n:
                self.cands[k] = (lo, n)
        by_fam = {}
        for k in self.cands:
            by_fam.setdefault(fu.family(self.names[k]), []).append(k)
        total = len(self.cands)
        dev, n_dev = set(), 0
        for fam in sorted(by_fam, key=lambda f: zlib.crc32((f + "|fmse").encode())):
            if n_dev < 0.1 * total and len(by_fam[fam]) <= 0.05 * total:
                dev.update(by_fam[fam]); n_dev += len(by_fam[fam])
        self.dev = sorted(dev); self.train = sorted(set(self.cands) - dev)

    def series(self, k):
        return self.ch[self.off[k]:self.off[k + 1]]

    def batch(self, keys, rng, n):
        X = np.empty((n, L)); Y = np.empty(n); Q = np.empty((n, PIN + 1, 21))
        i = 0
        while i < n:
            k = keys[rng.integers(len(keys))]
            lo, hi = self.cands[k]
            t = int(rng.integers(lo, hi))
            s = self.series(k)
            if not np.any(s[t - CTX:t] != 0.0):
                continue
            X[i] = s[t - L:t]; Y[i] = s[t]
            Q[i] = self.q[[self.row[(k, u)] for u in range(t - PIN, t + 1)]]
            i += 1
        return torch.tensor(X), torch.tensor(Q), torch.tensor(Y)


def per_window(q, X, Y):
    s = torch.sqrt((X[:, -CTX:] ** 2).mean(dim=1)) + 1e-12
    e = (Y / s)[:, None] - q / s[:, None]
    return torch.maximum(P.LEVELS21 * e, (P.LEVELS21 - 1.0) * e).mean(dim=1)


def main():
    torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
    D = Data(CACHE)
    os.makedirs(OUT, exist_ok=True)
    m = O.SelfEvalFM(CTX, per_level=os.environ.get("FMSE_PER_LEVEL", "0") == "1")   # 1: per-quantile offsets as well
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=1e-4)
    print(f"[fmse] cache {CACHE}: {len(D.cands)} series ({len(D.train)} train, {len(D.dev)} dev), {len(D.y)} cached positions; "
          f"corrector params {sum(p.numel() for p in m.parameters())}", flush=True)
    Xd, Qd, Yd = D.batch(D.dev, np.random.default_rng(123), 2048)
    with torch.no_grad():
        base_d = per_window(Qd[:, -1], Xd, Yd)
    print(f"[fmse] dev base (uncorrected model) pinball mean {base_d.mean():.5f} median {base_d.median():.5f}", flush=True)
    best, log, t0 = (float("inf"), None), [], time.time()
    for step in range(1, STEPS + 1):
        X, Q, Y = D.batch(D.train, rng, BATCH)
        m.train()
        s = torch.sqrt((X[:, -CTX:] ** 2).mean(dim=1)) + 1e-12
        res = m(X, Q, Y)
        loss = P.pinball(res["qX"] / s[:, None], Y / s)
        if LOSS in ("nll", "mix"):                 # the canonical reconstruction's log density, in context-scale units, clipped
            nll = -torch.clamp(O.recon_logpdf(res["qX"] / s[:, None], Y / s), -20.0, 20.0).mean()
            loss = nll if LOSS == "nll" else loss + 0.05 * nll
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
        if step % EVAL_EVERY == 0 or step == STEPS:
            m.eval()
            with torch.no_grad():
                pw = per_window(m(Xd, Qd)["qX"], Xd, Yd)
            d = pw - base_d
            rec = dict(step=step, train=round(loss.item(), 5), dev_mean=round(pw.mean().item(), 5), base_mean=round(base_d.mean().item(), 5),
                       paired_median_diff=round(d.median().item(), 6), share_better=round((d < 0).double().mean().item(), 4))
            log.append(rec)
            if pw.mean().item() < best[0]:
                best = (pw.mean().item(), step); torch.save(m.state_dict(), os.path.join(OUT, "corr.pt"))
            torch.save(m.state_dict(), os.path.join(OUT, "corr_last.pt"))
            print(f"step {step:5d}  dev pinball corrected {rec['dev_mean']:.5f} vs base {rec['base_mean']:.5f}  paired median diff "
                  f"{rec['paired_median_diff']:+.5f} (better on {100 * rec['share_better']:.1f}%)  ({time.time() - t0:.0f}s)", flush=True)
            json.dump({"best": best, "log": log}, open(os.path.join(OUT, "log.json"), "w"))
    print(f"[fmse] best dev mean {best[0]:.5f} @ {best[1]} (base {base_d.mean():.5f})", flush=True)


if __name__ == "__main__":
    main()
