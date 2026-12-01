#!/usr/bin/env bash
# Phase 0: seed variance of the headline recipe (full fine-tune, lr 1e-5, 2000 steps, pinball), then canonical scoring.
set -u
cd "$(dirname "$0")"
export SKATERS="${SKATERS:-$HOME/github/skaters}" TS_ARM=weekly TS_SYNTH=0 PYTHONUNBUFFERED=1
PY="$SKATERS/.venv-timestral/bin/python"
for seed in 1 2; do
  out=runs/28M_weekly_full_s$seed
  [ -f "$out/model.safetensors" ] && { echo "seed $seed already trained"; continue; }
  echo "=== $(date '+%T') train full seed $seed"
  TS_SEED=$seed TS_TRAIN=full TS_LR=1e-5 TS_STEPS=2000 TS_BATCH=64 TS_EVAL_EVERY=2000 TS_EVAL_SERIES=60 TS_OUT=$out "$PY" finetune.py | grep -E "dev step|saved"
done
echo "=== $(date '+%T') score seeds (exploration 300)"
CORPUS=weekly ARM_MAX=300 FT="28M:full-s1=runs/28M_weekly_full_s1,28M:full-s2=runs/28M_weekly_full_s2" ./score_canonical.sh
echo "=== $(date '+%T') done"
