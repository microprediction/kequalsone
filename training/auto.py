#!/usr/bin/env python3
"""Unattended driver for PLAN.md. Resumable (stage markers in runs/auto/), deadline-aware, stdlib only.

    caffeinate -i nohup python3 auto.py > runs/auto/driver.out 2>&1 &
    AUTO_HOURS=14  AUTO_DRY=1 python3 auto.py        # dry run: prints the commands, runs nothing

Rules baked in (from PLAN.md):
  * Recipes are chosen on the DEV slice (carved from train families) only. The held-out half is read once per
    final configuration: the first 300 series are the exploration set, everything after (ARM_SKIP=300) is fresh.
  * All scoring goes through skaters' run_arm.py into canonical stores; all tables are read from
    summarize_canonical.py output (with a CANON_SUFFIX, so tracked summaries are never overwritten).
  * A failed stage is logged and skipped, not retried; a stage that would not fit before the deadline is skipped.
  * Nothing leaves this machine: no pushes, no issues, no deletions.
"""
from __future__ import annotations
import csv, json, os, re, subprocess, sys, time, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SK = Path(os.environ.get("SKATERS", Path.home() / "github" / "skaters"))
PY = str(SK / ".venv-timestral" / "bin" / "python")
AUTO = ROOT / "runs" / "auto"; AUTO.mkdir(parents=True, exist_ok=True)
HOURS = float(os.environ.get("AUTO_HOURS", 14)); T0 = time.time(); DEADLINE = T0 + HOURS * 3600
DRY = bool(os.environ.get("AUTO_DRY"))
STATE_F = AUTO / "state.json"
STATE = json.loads(STATE_F.read_text()) if STATE_F.exists() else {}
EXPLORE, FRESH_SKIP = 300, 300                       # first 300 held-out series are the exploration set
BASE = dict(mode="full", lr="1e-5", steps=2000, loss="pinball")   # the recipe that won the first look


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(AUTO / "driver.log", "a") as fh: fh.write(line + "\n")


def save_state(): STATE_F.write_text(json.dumps(STATE, indent=1, default=str))
def left_min(): return (DEADLINE - time.time()) / 60


def sh(cmd, env=None, out=None, cwd=ROOT):
    log("$ " + " ".join(str(c) for c in cmd) + (f"   [{', '.join(f'{k}={v}' for k, v in (env or {}).items() if k.startswith(('TS_', 'FT', 'ARM', 'STORE', 'REP', 'CORPUS', 'CANON')))}]" if env else ""))
    if DRY: return 0
    full = {**os.environ, **{k: str(v) for k, v in (env or {}).items()}}
    fh = open(out, "a") if out else subprocess.DEVNULL
    return subprocess.run([str(c) for c in cmd], cwd=cwd, env=full, stdout=fh, stderr=subprocess.STDOUT).returncode


def stage(name, need_min):
    def deco(fn):
        marker = AUTO / f"{name}.done"
        if marker.exists(): log(f"[{name}] already done"); return fn
        if left_min() < need_min: log(f"[{name}] skipped: {left_min():.0f} min left, needs ~{need_min}"); return fn
        log(f"[{name}] start ({left_min():.0f} min left)")
        try:
            fn(); marker.touch(); log(f"[{name}] done")
        except Exception:                                               # noqa: BLE001
            log(f"[{name}] FAILED\n" + traceback.format_exc()); (AUTO / f"{name}.failed").touch()
        return fn
    return deco


# ------------------------------------------------------------------ building blocks
DEV = re.compile(r"dev step (\d+):.*?median ([+-][\d.]+) nats \| series better/worse (\d+)/(\d+) of (\d+)")

def parse_dev(path):
    """(median dLL vs zero-shot, better, worse, n) from the last dev line of a finetune log, on the DEV slice."""
    if not Path(path).exists(): return None
    hits = DEV.findall(Path(path).read_text())
    if not hits: return None
    s, med, b, w, n = hits[-1]
    return float(med), int(b), int(w), int(n)


def train(tag, size="28M", arm="weekly", mode="full", lr="1e-5", steps=2000, loss="pinball", seed=0, batch=64):
    out = AUTO / tag
    logp = AUTO / f"{tag}.train.log"
    if not (out / "model.safetensors").exists():
        env = dict(TS_SIZE=size, TS_ARM=arm, TS_TRAIN=mode, TS_LR=lr, TS_STEPS=steps, TS_LOSS=loss, TS_SEED=seed,
                   TS_BATCH=batch, TS_EVAL_EVERY=steps, TS_EVAL_SERIES=159, TS_OUT=out, TS_SYNTH=0,
                   SKATERS=SK, PYTHONUNBUFFERED=1)
        sh([PY, "finetune.py"], env, logp)
    return out, parse_dev(logp)


def score(ft, corpus="weekly", fresh=False, rep=True):
    """ft: {tag: (size, checkpoint dir)}. Explore = first 300 held-out econ series into preds/;
    fresh = everything after them, into preds_fresh/ (so the two never mix in a summary)."""
    env = dict(SKATERS=SK, CORPUS=corpus, REP="1" if rep else "0",
               FT=",".join(f"{sz}:{tag}={path}" for tag, (sz, path) in ft.items()),
               STORE="preds_fresh" if fresh else "preds", ARM_SKIP=FRESH_SKIP if fresh else 0, ARM_MAX=0 if fresh else EXPLORE)
    sh(["bash", ROOT / "score_canonical.sh"], env, AUTO / "score.log")


def summarize(fresh, suffix):
    env = dict(PYTHONPATH="../src:.", CANON_SUFFIX=suffix, CANON_PREDS=SK / "benchmarks" / ("preds_fresh" if fresh else "preds"))
    sh([PY, "summarize_canonical.py"], env, AUTO / "summarize.log", cwd=SK / "benchmarks")


def table(suffix, study, models=None):
    p = SK / "benchmarks" / f"canonical_summary_vs_laplace{suffix}.csv"
    if DRY or not p.exists(): return {}
    rows = {r["model"]: r for r in csv.DictReader(open(p)) if r["study"] == study}
    log(f"--- {study} [{suffix}]: model | n | W/D/L | median dLL vs laplace | q25 | CRPS ratio")
    for m, r in sorted(rows.items()):
        if models and m not in models: continue
        log(f"    {m:46s} {r['n_series']:>4s}  {r['win']}/{r['draw']}/{r['loss']}  {float(r['med_dLL']):+.4f}  {float(r['q25_dLL']):+.4f}  {float(r['med_crps_ratio']):.4f}")
    return rows


def med(rows, model):
    try: return float(rows[model]["med_dLL"])
    except Exception: return None                                        # noqa: BLE001


# ------------------------------------------------------------------ the stages (PLAN.md)
@stage("p0_wait_seeds", 1)
def _():
    """Phase 0: run_seeds.sh trains/scores seeds 1 and 2 of the headline recipe; wait for it, then read the spread."""
    logf = ROOT / "runs" / "seeds.log"
    for _ in range(90):                                                   # up to 45 minutes
        if DRY or (logf.exists() and re.search(r"=== \S+ done", logf.read_text())): break
        time.sleep(30)
    summarize(False, "_tsfm")
    rows = table("_tsfm", "weekly:econ", {"Timestral-28M(q21)", "Timestral-28M-ft(full)(q21)", "Timestral-28M-ft(full-s1)(q21)", "Timestral-28M-ft(full-s2)(q21)"})
    vals = [med(rows, f"Timestral-28M-ft({t})(q21)") for t in ("full", "full-s1", "full-s2")]
    vals = [v for v in vals if v is not None]
    z = med(rows, "Timestral-28M(q21)")
    if len(vals) >= 2:
        STATE["seed_medians"] = vals; STATE["seed_spread"] = max(vals) - min(vals); STATE["zero_shot_median"] = z
        STATE["seeds_ok"] = (min(vals) - (z or 0)) > STATE["seed_spread"]    # gain over zero-shot exceeds the spread across seeds
        log(f"seed medians vs laplace {vals}; spread {STATE['seed_spread']:.4f}; zero-shot {z}; gain>spread: {STATE['seeds_ok']}")
    save_state()


@stage("p1_fresh_baselines", 45)
def _():
    """Fresh held-out series (never looked at) for the first-look arms, including the +rep variants."""
    ft = {t: ("28M", ROOT / "runs" / d) for t, d in [("head", "28M_weekly_head"), ("last", "28M_weekly_last"),
          ("full", "28M_weekly_full"), ("full-s1", "28M_weekly_full_s1"), ("full-s2", "28M_weekly_full_s2")]}
    ft = {t: v for t, v in ft.items() if DRY or (v[1] / "model.safetensors").exists()}
    score(ft, "weekly", fresh=True, rep=True)
    summarize(True, "_tsfm_fresh")
    table("_tsfm_fresh", "weekly:econ")


GRID = [(lr, steps, loss) for steps in (2000, 6000) for loss in ("pinball", "mix") for lr in ("1e-5", "5e-6", "2e-5", "5e-5")]

@stage("p1_grid", 200)
def _():
    """Full fine-tune grid, chosen on DEV only (median dLL vs zero-shot on the dev slice, better-worse as tie-break)."""
    results = STATE.setdefault("grid", {})
    for lr, steps, loss in GRID:
        key = f"lr{lr}_s{steps}_{loss}"
        est = 6 + steps / 2000 * 5
        if key in results: continue
        if left_min() < est + 120: log(f"grid: stopping early, {left_min():.0f} min left"); break
        out, dev = train(f"grid_{key}", lr=lr, steps=steps, loss=loss)
        results[key] = dict(lr=lr, steps=steps, loss=loss, dev=dev, out=str(out)); save_state()
        log(f"grid {key}: dev {dev}")
    ok = {k: v for k, v in results.items() if v["dev"]}
    if not ok: raise RuntimeError("no grid result parsed")
    best = max(ok, key=lambda k: (ok[k]["dev"][0], ok[k]["dev"][1] - ok[k]["dev"][2]))
    STATE["best"] = dict(key=best, **{k: ok[best][k] for k in ("lr", "steps", "loss")}, dev=ok[best]["dev"])
    STATE["grid_beats_zero_shot"] = ok[best]["dev"][0] > 0.003            # stop rule: needs a real dev gain
    log(f"grid best on dev: {best} {ok[best]['dev']}; beats zero-shot by > 0.003: {STATE['grid_beats_zero_shot']}")
    save_state()


def recipe():
    b = STATE.get("best")
    return dict(mode="full", lr=b["lr"], steps=b["steps"], loss=b["loss"]) if b and STATE.get("grid_beats_zero_shot") else dict(BASE)


@stage("p1_best_seeds", 60)
def _():
    r = recipe(); log(f"best recipe: {r}")
    ft = {}
    for seed in (0, 1, 2):
        out, dev = train(f"best_s{seed}", seed=seed, **r)
        ft[f"best-s{seed}"] = ("28M", out); log(f"best seed {seed}: dev {dev}")
    STATE["best_ft"] = {t: str(v[1]) for t, v in ft.items()}; save_state()
    score(ft, "weekly", fresh=False, rep=True); summarize(False, "_tsfm")
    score(ft, "weekly", fresh=True, rep=True); summarize(True, "_tsfm_fresh")
    table("_tsfm", "weekly:econ"); table("_tsfm_fresh", "weekly:econ")


@stage("p2_pooling", 150)
def _():
    """Weekly-only vs monthly-only vs pooled, scored on both held-out halves. Needs the multi-corpus finetune.py."""
    if "multi" not in (ROOT / "finetune.py").read_text():
        raise RuntimeError("finetune.py has no multi-corpus support yet")
    r = recipe(); ft = {}
    for tag, arm in (("monthly-only", "monthly"), ("pooled", "weekly,monthly")):
        out, dev = train(f"p2_{tag}", arm=arm, **r); ft[tag] = ("28M", out); log(f"{tag}: dev {dev}")
    if STATE.get("best_ft"): ft["weekly-only"] = ("28M", Path(STATE["best_ft"]["best-s0"]))
    for corpus in ("weekly", "monthly"):
        score(ft, corpus, fresh=False, rep=True); summarize(False, "_tsfm"); table("_tsfm", f"{corpus}:econ")
        score(ft, corpus, fresh=True, rep=True); summarize(True, "_tsfm_fresh"); table("_tsfm_fresh", f"{corpus}:econ")


@stage("p3_sizes", 150)
def _():
    """Same recipe at 5M, 123M, 209M (learning rate scaled down with size); the headline is tuned-28M vs zero-shot-209M."""
    r = recipe(); ft = {}
    for size, scale in (("5M", 1.0), ("123M", 0.5), ("209M", 0.35)):
        if left_min() < 100: log(f"sizes: stopping before {size}"); break
        lr = f"{float(r['lr']) * scale:.2e}"
        out, dev = train(f"p3_{size}", size=size, **{**r, "lr": lr}); ft[f"full-{size}"] = (size, out); log(f"{size}: dev {dev}")
    if STATE.get("best_ft"): ft["full-28M"] = ("28M", Path(STATE["best_ft"]["best-s0"]))
    score(ft, "weekly", fresh=False, rep=False); summarize(False, "_tsfm")
    score(ft, "weekly", fresh=True, rep=False); summarize(True, "_tsfm_fresh")
    table("_tsfm", "weekly:econ"); table("_tsfm_fresh", "weekly:econ")


@stage("p4_warp_r01", 20)
def _():
    """Exploratory, log only (the warp is not a registered arm yet, so it is NOT a canonical result): laplace-only rungs."""
    if not (ROOT / "runs" / "tapes_weekly.npz").exists(): raise RuntimeError("tapes not built yet")
    rc = sh([PY, "warp.py", "ladder"], dict(SKATERS=SK, TS_ARM="weekly", TS_SYNTH=1), AUTO / "warp_ladder.log")
    if rc != 0: raise RuntimeError(f"warp.py ladder exited {rc} (137/-9 = killed, usually memory); see runs/auto/warp_ladder.log")


@stage("p5_final", 5)
def _():
    summarize(False, "_tsfm"); summarize(True, "_tsfm_fresh")
    log("=== FINAL TABLES (canonical summaries) ===")
    for suf in ("_tsfm", "_tsfm_fresh"):
        for study in ("weekly:econ", "monthly:econ"): table(suf, study)
    log(f"state: {json.dumps(STATE, default=str)[:1500]}")


log(f"driver finished at {time.strftime('%H:%M:%S')}, {left_min():.0f} min of budget unused")
