#!/usr/bin/env bash
# Full re-score of every Warp-* row with both fixes (cache key = whole series; float32 PIT binning). laplace rows kept.
set -u
cd ~/github/skaters
S=${LOGDIR:-$HOME/github/kequalsone/results/logs}
export PYTHONPATH=src:benchmarks FM_DEVICE=cpu OMP_NUM_THREADS=6 WARP_RUNS=$HOME/github/tsfm-finetune/runs W_TAG=_h1000 W_HIST=1000 \
  ARM_SPLIT=valid ARM_REGIME=econ
dropall() { python3 $(dirname $0)/keep_laplace.py "$1"; }
one() {  # arm dir skip max methods suffix bases...
  arm=$1; d=$2; skip=$3; max=$4; meth=$5; suf=$6; shift 6
  dropall $d/arms__$arm.csv >> $S/rescore_all.log
  TS_ARM=$arm WARP_HEADS=benchmarks/warp_heads/warp_${arm}_h1000_ ARM_CORPUS=$arm ARM_METHODS="$meth" ARM_SKIP=$skip ARM_MAX=$max \
    PRED_OUT=$d/arms__$arm.csv .venv-timestral/bin/python -u benchmarks/run_arm.py > $d/rescore.log 2>&1
  echo "[$(date '+%H:%M')] $d: $(tail -1 $d/rescore.log)" >> $S/rescore_all.log
  for b in "$@"; do
    CANON_PREDS=$d CANON_SUFFIX=$suf CANON_BASELINE="$b" CANON_PER_SERIES=1 .venv-timestral/bin/python benchmarks/summarize_canonical.py > /dev/null 2>&1
  done
}
one weekly benchmarks/ev_pt2_weekly 400 0 "Warp-PT2,Warp-PF2,Warp-R2a,Warp-PF,Warp-R1,laplace" _fix32_weekly laplace Warp-R2a
one monthly benchmarks/ev_pt2_monthly 600 1163 "Warp-PT2,Warp-PF2,Warp-R2a,Warp-R1,laplace" _fix32_monthly laplace Warp-R2a
one weekly benchmarks/ev_pt 0 0 "Warp-PT,Warp-PF,Warp-R1,laplace" _fix32_step1 laplace Warp-R1
echo "[$(date '+%H:%M')] all done" >> $S/rescore_all.log
