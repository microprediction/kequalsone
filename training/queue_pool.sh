#!/usr/bin/env bash
# Queued after the weekly pool run: Pool2 on the GIFT-derived series (laplace + fine-tuned+rep; no warp heads needed).
set -u
SKATERS="${SKATERS:-$HOME/github/skaters}"; HERE="$(cd "$(dirname "$0")" && pwd)"
while pgrep -f "run_arm.py" >/dev/null; do sleep 60; done
cd "$SKATERS" || exit 1; mkdir -p benchmarks/preds_gift_pool
export PYTHONPATH=src:benchmarks FM_DEVICE=cpu OMP_NUM_THREADS=4 TIMESTRAL_FT="28M:best=$HERE/runs/auto/best_s0"
ARM_METHODS="laplace,Pool2-best,Timestral-28M-ft(best)(q21)+rep" ARM_CORPUS=gift ARM_REGIME=econ \
  PRED_OUT=benchmarks/preds_gift_pool/Pool__gift.csv "$SKATERS/.venv-timestral/bin/python" -u benchmarks/run_arm.py | tail -1
