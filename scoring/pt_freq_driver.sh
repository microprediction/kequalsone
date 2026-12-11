#!/usr/bin/env bash
# #423 step 3: the partition warp with laplace and Timestral features on monthly and M4 hourly, same discipline as weekly.
# Per arm: (hourly only) corpus cache from the local M4 file; laplace tapes; Timestral features; fixed-bin ladder (R0-R2b);
# partition fits + held-out tables (warp_pt_r2.py), split continuous/sticky x design/fresh. This Mac only.
set -u
SK=$HOME/github/skaters; PY=$SK/.venv-timestral/bin/python
S=${S:-$PWD/scratch}; mkdir -p $S
LOG=$S/pt_freq.log
export PYTHONPATH=$SK/src:$SK/benchmarks WARP_RUNS=$HOME/github/tsfm-finetune/runs W_TAG=_h1000 W_HIST=1000 OMP_NUM_THREADS=6
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG; }
cd $SK
if [ ! -f benchmarks/preds/_corpus_m4-hourly.jsonl ]; then
  log "building m4-hourly corpus cache from the local M4 file"
  CORPUS_ARMS=m4-hourly python3 benchmarks/build_corpus_cache.py >> $LOG 2>&1
fi
for arm in monthly m4-hourly; do
  case $arm in monthly) store=benchmarks/ev_n_m/arms__monthly.csv; cap=3000;; m4-hourly) store=benchmarks/ev_n_h/arms__m4-hourly.csv; cap=0;; esac
  export TS_ARM=$arm W_MAXSERIES=$cap
  log "[$arm] tapes (cap $cap)"
  [ -f $WARP_RUNS/tapes_${arm}_h1000.npz ] || $PY -u benchmarks/warp_train.py tapes > $S/pt_${arm}_tapes.log 2>&1
  log "[$arm] $(tail -1 $S/pt_${arm}_tapes.log)"
  log "[$arm] Timestral features"
  [ -f $WARP_RUNS/t5_${arm}_h1000.npz ] || $PY -u benchmarks/warp_train.py t5 > $S/pt_${arm}_t5.log 2>&1
  log "[$arm] $(tail -1 $S/pt_${arm}_t5.log)"
  log "[$arm] fixed-bin ladder"
  $PY -u benchmarks/warp_train.py ladder > $S/pt_${arm}_ladder.log 2>&1
  grep "^R" $S/pt_${arm}_ladder.log | cut -c1-170 | tee -a $LOG
  log "[$arm] partition fits"
  PT_DESIGN_STORE=$store $PY -u benchmarks/warp_pt_r2.py > $S/pt_${arm}_r2.log 2>&1
  log "[$arm] done: $S/pt_${arm}_r2.log"
done
log "all done"
