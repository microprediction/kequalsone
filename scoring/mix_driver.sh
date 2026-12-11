#!/usr/bin/env bash
# Atom-mixture predictive (warp_atom_mix.py) on the weekly and monthly fresh sets, in parallel.
set -u
cd ~/github/skaters
S=${LOGDIR:-$HOME/github/kequalsone/results/logs}
export PYTHONPATH=src:benchmarks WARP_RUNS=$HOME/github/tsfm-finetune/runs W_TAG=_h1000 W_HIST=1000 OMP_NUM_THREADS=3
TS_ARM=weekly PT_DESIGN_STORE=benchmarks/ev_lev/Views__weekly.csv .venv-timestral/bin/python -u benchmarks/warp_atom_mix.py > $S/mix_weekly.log 2>&1 &
TS_ARM=monthly PT_DESIGN_STORE=benchmarks/ev_n_m/arms__monthly.csv .venv-timestral/bin/python -u benchmarks/warp_atom_mix.py > $S/mix_monthly.log 2>&1 &
wait
