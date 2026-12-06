#!/usr/bin/env bash
# Atom mixture, step (a)+(b): tape (warp_atom_mix.py: old / new / fallback pi heads) and canonical arms
# (Warp-I_atom, Warp-R2a_ar_atom, Warp-R2a_ar_atomfb) on the weekly and monthly fresh sets, side by side.
set -u
cd ~/github/skaters
S=${LOGDIR:-$HOME/github/kequalsone/results/logs}
export PYTHONPATH=src:benchmarks WARP_RUNS=$HOME/github/tsfm-finetune/runs W_TAG=_h1000 W_HIST=1000 OMP_NUM_THREADS=3 FM_DEVICE=cpu
LOG=$S/mix2_driver.log
log() { echo "[$(date '+%m-%d %H:%M')] $*" >> $LOG; }
for arm in weekly monthly; do
  case $arm in weekly) store=benchmarks/ev_lev/Views__weekly.csv;; monthly) store=benchmarks/ev_n_m/arms__monthly.csv;; esac
  rm -f benchmarks/warp_heads/warp_${arm}_h1000_atom.pkl
  TS_ARM=$arm PT_DESIGN_STORE=$store MIX_PER_SERIES=$S/mix2_${arm}_per_series.csv \
    .venv-timestral/bin/python -u benchmarks/warp_atom_mix.py > $S/mix2_${arm}.log 2>&1 &
  log "[$arm] tape started"
done
for arm in weekly monthly; do
  while [ ! -f benchmarks/warp_heads/warp_${arm}_h1000_atom.pkl ]; do sleep 20; done
  case $arm in weekly) skip=400; max=0;; monthly) skip=600; max=1163;; esac
  d=benchmarks/ev_mix_$arm; mkdir -p $d; rm -f $d/sidecar.csv
  log "[$arm] head saved; canonical started"
  ( TS_ARM=$arm WARP_ATOM_SCORE=avg WARP_HEADS=benchmarks/warp_heads/warp_${arm}_h1000_ WARP_MIX_SIDECAR=$d/sidecar.csv \
    ARM_CORPUS=$arm ARM_SPLIT=valid ARM_REGIME=econ \
    ARM_METHODS="Warp-I,Warp-R2a_ar,Warp-I_atom,Warp-R2a_ar_atom,Warp-R2a_ar_atomfb,laplace" \
    ARM_SKIP=$skip ARM_MAX=$max PRED_OUT=$d/arms__$arm.csv .venv-timestral/bin/python -u benchmarks/run_arm.py > $d/run.log 2>&1
    log "[$arm] canonical $(tail -1 $d/run.log)"
    for b in laplace Warp-R2a_ar; do
      CANON_PREDS=$d CANON_SUFFIX=_mix_$arm CANON_BASELINE="$b" CANON_PER_SERIES=1 .venv-timestral/bin/python benchmarks/summarize_canonical.py > /dev/null 2>&1
    done
    log "[$arm] summarized" ) &
done
wait
log "all done"
