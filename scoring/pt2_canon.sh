#!/usr/bin/env bash
# Canonical re-measure of the Timestral-feature partition warps (Warp-PT2 / Warp-PF2) on the fresh sets.
# weekly: ARM_SKIP=400 (design = first 400 valid econ series); monthly: ARM_SKIP=600, ARM_MAX=1163 (tape fresh set size).
set -u
cd ~/github/skaters
export PYTHONPATH=src:benchmarks FM_DEVICE=cpu OMP_NUM_THREADS=6 WARP_RUNS=$HOME/github/tsfm-finetune/runs W_TAG=_h1000 W_HIST=1000
S=/private/tmp/claude-501/-Users-petercotton-github-skaters/b781c57e-de6d-4d36-a466-1594eab5746c/scratchpad
run() {  # arm skip max methods
  arm=$1; d=benchmarks/ev_pt2_$arm; mkdir -p $d
  echo "[$(date '+%m-%d %H:%M')] $arm start" >> $S/pt2_canon.log
  TS_ARM=$arm WARP_HEADS=benchmarks/warp_heads/warp_${arm}_h1000_ ARM_METHODS="$4" ARM_CORPUS=$arm ARM_SPLIT=valid ARM_REGIME=econ \
    ARM_SKIP=$2 ARM_MAX=$3 PRED_OUT=$d/arms__$arm.csv .venv-timestral/bin/python -u benchmarks/run_arm.py > $d/run.log 2>&1
  echo "[$(date '+%m-%d %H:%M')] $arm scored: $(tail -1 $d/run.log)" >> $S/pt2_canon.log
  for b in laplace Warp-R2a; do
    CANON_PREDS=$d CANON_SUFFIX=_pt2_$arm CANON_BASELINE="$b" CANON_PER_SERIES=1 .venv-timestral/bin/python benchmarks/summarize_canonical.py >> $S/pt2_canon_${arm}.out 2>&1
  done
  echo "[$(date '+%m-%d %H:%M')] $arm summarized" >> $S/pt2_canon.log
}
run weekly 400 0 "Warp-PT2,Warp-PF2,Warp-R2a,Warp-PF,Warp-R1,laplace"
run monthly 600 1163 "Warp-PT2,Warp-PF2,Warp-R2a,Warp-R1,laplace"
echo "[$(date '+%m-%d %H:%M')] all done" >> $S/pt2_canon.log
