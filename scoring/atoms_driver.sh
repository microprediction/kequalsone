#!/usr/bin/env bash
# The warp at atoms: randomised-PIT heads (ladder R0-R2b with W_ATOM=rand, PT2/PF2 in warp_atoms_eval.py), the tape
# evaluation (point / proper / repeat-event), then the canonical fresh sets with WARP_ATOM_SCORE=avg and Warp-I.
set -u
cd ~/github/skaters
S=${LOGDIR:-$HOME/github/kequalsone/results/logs}
LOG=$S/atoms_driver.log
export PYTHONPATH=src:benchmarks WARP_RUNS=$HOME/github/tsfm-finetune/runs W_TAG=_h1000 W_HIST=1000 OMP_NUM_THREADS=6 FM_DEVICE=cpu
log() { echo "[$(date '+%m-%d %H:%M')] $*" >> $LOG; }
for arm in weekly monthly; do
  case $arm in weekly) store=benchmarks/ev_lev/Views__weekly.csv; skip=400; max=0;; monthly) store=benchmarks/ev_n_m/arms__monthly.csv; skip=600; max=1163;; esac
  export TS_ARM=$arm
  log "[$arm] randomised ladder"
  W_ATOM=rand W_HEADTAG=_ar .venv-timestral/bin/python -u benchmarks/warp_train.py ladder > $S/atoms_${arm}_ladder.log 2>&1
  grep "^R" $S/atoms_${arm}_ladder.log | cut -c1-170 >> $LOG
  log "[$arm] tape evaluation"
  PT_DESIGN_STORE=$store .venv-timestral/bin/python -u benchmarks/warp_atoms_eval.py > $S/atoms_${arm}_eval.log 2>&1
  log "[$arm] tape evaluation done"
done
for arm in weekly monthly; do
  case $arm in weekly) skip=400; max=0;; monthly) skip=600; max=1163;; esac
  d=benchmarks/ev_atoms_$arm; mkdir -p $d
  log "[$arm] canonical (WARP_ATOM_SCORE=avg)"
  TS_ARM=$arm WARP_ATOM_SCORE=avg WARP_HEADS=benchmarks/warp_heads/warp_${arm}_h1000_ ARM_CORPUS=$arm ARM_SPLIT=valid ARM_REGIME=econ \
    ARM_METHODS="Warp-I,Warp-R1,Warp-R2a,Warp-PT2,Warp-PF2,Warp-R1_ar,Warp-R2a_ar,Warp-PT2_ar,Warp-PF2_ar,laplace" \
    ARM_SKIP=$skip ARM_MAX=$max PRED_OUT=$d/arms__$arm.csv .venv-timestral/bin/python -u benchmarks/run_arm.py > $d/run.log 2>&1
  log "[$arm] $(tail -1 $d/run.log)"
  for b in laplace Warp-I Warp-R2a_ar; do
    CANON_PREDS=$d CANON_SUFFIX=_atoms_$arm CANON_BASELINE="$b" CANON_PER_SERIES=1 .venv-timestral/bin/python benchmarks/summarize_canonical.py > /dev/null 2>&1
  done
  log "[$arm] summarized"
done
log "all done"
