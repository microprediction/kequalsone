"""Tape vs canonical for the atom mixture (warp_atom_mix.py vs the Warp-*_atom arms through run_arm/summarize_canonical).

Per series and model: the tape's mean log increment over laplace and its mean CRPS / repeat Brier, against the canonical
per-series dLL and CRPS ratio, plus the repeat Brier from the arm's sidecar (WARP_MIX_SIDECAR). Sticky / continuous as
split_per_series (an exact zero among the last 64 targets).

    python benchmarks/compare_mix.py <arm> <tape per-series csv> <canonical per-series csv> <sidecar csv>
"""
from __future__ import annotations
import csv
import json
import os
import sys
import zlib
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAIRS = (("warp", "Warp-R2a_ar"), ("mixL", "Warp-I_atom"), ("mixW", "Warp-R2a_ar_atom"), ("mixWfb", "Warp-R2a_ar_atomfb"))
SIDE = {"I_atom": "mixL", "R2a_ar_atom": "mixW", "R2a_ar_atomfb": "mixWfb"}


def main(arm, tape_path, canon_path, side_path):
    corpus = {}
    with open(os.path.join(HERE, "preds", f"_corpus_{arm}.jsonl")) as fh:
        for line in fh:
            r = json.loads(line); corpus[r["sid"]] = np.asarray(r["ch"][-1000:], dtype=float)
    key2sid = defaultdict(list)                  # identical series (e.g. all-zero changes) share a key: credit each
    for sid, ch in corpus.items():
        key2sid[zlib.crc32(ch.tobytes())].append(sid)
    sticky = {sid: bool((ch[-64:] == 0.0).any()) for sid, ch in corpus.items()}

    tape = {}
    for r in csv.DictReader(open(tape_path)):
        tape[(r["series"], r["model"])] = r
    canon = {}
    for r in csv.DictReader(open(canon_path)):
        canon[(r["series"], r["model"])] = r
    # sidecar Brier per (series, tape model), and laplace's from P_lap(A)
    acc = defaultdict(list); acc_lap = defaultdict(list)
    for line in open(side_path):
        rung, key, i, pi, PL, PW, rep = line.strip().split(",")
        rep = float(rep)
        for sid in key2sid.get(int(key), ()):
            acc[(sid, SIDE[rung])].append((float(pi) - rep) ** 2)
            if rung == "R2a_ar_atom":
                acc_lap[sid].append((float(PL) - rep) ** 2)
                acc[(sid, "warp")].append((float(PW) - rep) ** 2)
    sids = sorted({s for s, _ in canon})
    print(f"[compare] {arm}: {len(sids)} canonical series, {len({s for s, _ in tape})} tape series")
    for sub in ("sticky", "continuous"):
        S = [s for s in sids if sticky[s] == (sub == "sticky")]
        print(f"\n== {sub} ({len(S)} series)")
        print(f"  {'model':22s} {'CRPS tape':>9s} {'canon':>7s}   {'Brier tape':>10s} {'canon':>7s} {'lap':>7s}   "
              f"{'dLL tape':>9s} {'canon':>8s}  W/D/L canon     |tape-canon| dLL: max, n > 1e-3")
        for tn, cn in PAIRS:
            ok = [s for s in S if (s, tn) in tape and (s, cn) in canon]
            if not ok:
                continue
            # CRPS on the series where the canonical ratio exists: the arm CSV prints CRPS to 6 decimals, so laplace's
            # reads 0 on all-repeat series and summarize_canonical leaves the ratio blank there
            okc = [s for s in ok if canon[(s, cn)]["crps_ratio"]]
            ct = np.median([float(tape[(s, tn)]["crps"]) / max(float(tape[(s, tn)]["crps_lap"]), 1e-300) for s in okc])
            cc = np.median([float(canon[(s, cn)]["crps_ratio"]) for s in okc])
            okb = [s for s in ok if acc.get((s, tn))]
            bt = np.mean([float(tape[(s, tn)]["brier"]) for s in okb]) if okb else float("nan")
            bc = np.mean([np.mean(acc[(s, tn)]) for s in okb]) if okb else float("nan")
            bl = np.mean([float(tape[(s, tn)]["brier_lap"]) for s in okb]) if okb else float("nan")
            dt = np.array([float(tape[(s, tn)]["dLL"]) for s in ok]); dc = np.array([float(canon[(s, cn)]["dLL"]) for s in ok])
            v = [canon[(s, cn)]["verdict"] for s in ok]
            diff = np.abs(dt - dc)
            print(f"  {tn + ' / ' + cn:22s} {ct:9.4f} {cc:7.4f}   {bt:10.4f} {bc:7.4f} {bl:7.4f}   {np.median(dt):+9.4f} {np.median(dc):+8.4f}  "
                  f"{v.count('W'):4d}/{v.count('D'):4d}/{v.count('L'):4d}   {diff.max():.4f}, {(diff > 1e-3).sum()}"
                  f"   (CRPS on {len(okc)}, Brier on {len(okb)} series)")
            worst = sorted(zip(diff, ok), reverse=True)[:3]
            if worst[0][0] > 1e-3:
                print("      largest gaps: " + "; ".join(f"{s} tape {float(tape[(s, tn)]['dLL']):+.4f} canon {float(canon[(s, cn)]['dLL']):+.4f}" for _, s in worst))


if __name__ == "__main__":
    main(*sys.argv[1:5])
