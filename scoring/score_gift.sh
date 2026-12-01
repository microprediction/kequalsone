#!/usr/bin/env bash
# Out-of-domain forgetting check: score laplace, zero-shot Timestral-28M and the FRED-fine-tuned checkpoints
# on GIFT-Eval-derived series (corpus cache benchmarks/preds/_corpus_gift.jsonl, built from runs/gift_data),
# through skaters' canonical runner. No family split (none of this data was trained on). Resumable.
#   SKATERS=~/github/skaters ./score_gift.sh      -> skaters/benchmarks/preds_gift/<arm>__gift.csv
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; SKATERS="${SKATERS:-$HOME/github/skaters}"; PY="$SKATERS/.venv-timestral/bin/python"
STORE="${STORE:-preds_gift}"
list="28M:best-s0=$HERE/runs/auto/best_s0,28M:best-s1=$HERE/runs/auto/best_s1,28M:best-s2=$HERE/runs/auto/best_s2"
arms=("laplace" "Timestral-28M(q21)" "Timestral-28M-ft(best-s0)(q21)" "Timestral-28M-ft(best-s1)(q21)" "Timestral-28M-ft(best-s2)(q21)")
cd "$SKATERS" || exit 1
mkdir -p "benchmarks/$STORE"
export PYTHONPATH=src:benchmarks FM_DEVICE=cpu TIMESTRAL_FT="$list" OMP_NUM_THREADS="${THREADS:-4}"
for arm in "${arms[@]}"; do
  echo "=== $(date '+%T') $arm on gift [$STORE]"
  ARM_METHODS="$arm" ARM_CORPUS=gift ARM_REGIME=econ PRED_OUT="benchmarks/$STORE/${arm}__gift.csv" "$PY" -u benchmarks/run_arm.py | tail -1
done
