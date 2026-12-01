#!/usr/bin/env bash
# Score laplace, the released Timestral(s), and fine-tuned checkpoints through skaters' canonical runner,
# into a canonical store (skaters/benchmarks/<STORE>/<arm>__<corpus>.csv). Same shape as run_timestral_study.sh.
# Resumable: run_arm.py skips (series, method) pairs already in the file.
#
#   SKATERS=~/github/skaters CORPUS=weekly ARM_MAX=300 \
#   FT="28M:full=runs/28M_weekly_full,28M:last=runs/28M_weekly_last" ./score_canonical.sh
#
#   ARM_SKIP=300 ARM_MAX=569 STORE=preds_fresh   # the held-out series nobody has looked at, in their own store
#   WARP=1                                       # also score Warp-R1/R2a/R2b (heads in skaters benchmarks/warp_heads/, trained by: W_TAG=_h1000 W_HIST=1000 python benchmarks/warp_train.py tapes, t5, ladder)
#   REP=1                                        # also score the "+rep" (will-repeat) variant of every Timestral arm
#
# Then, in skaters:  CANON_SUFFIX=_tsfm [CANON_PREDS=benchmarks/preds_fresh] python benchmarks/summarize_canonical.py
# (CANON_SUFFIX keeps the tracked canonical_summary_*.csv from being overwritten by this machine's partial store.)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
SKATERS="${SKATERS:-$HOME/github/skaters}"; CORPUS="${CORPUS:-weekly}"; MAXS="${ARM_MAX:-300}"; SKIP="${ARM_SKIP:-0}"
STORE="${STORE:-preds}"; REP="${REP:-0}"; FT="${FT:-}"; PY="$SKATERS/.venv-timestral/bin/python"
abs() { case "$1" in /*) echo "$1";; *) echo "$HERE/$1";; esac; }
gates=""; WARP_ARMS=""; list=""; arms=("laplace"); sizes=" 28M "
for e in ${FT//,/ }; do                       # zero-shot row for every size that appears, then the tuned arms
  sz="${e%%:*}"; case "$sizes" in *" $sz "*) ;; *) sizes="$sizes$sz ";; esac
done
for sz in $sizes; do arms+=("Timestral-$sz(q21)"); done
for e in ${FT//,/ }; do
  sz="${e%%:*}"; rest="${e#*:}"; tag="${rest%%=*}"; path="$(abs "${rest#*=}")"
  list="${list:+$list,}$sz:$tag=$path"; arms+=("Timestral-$sz-ft($tag)(q21)")
  gates="${gates:+$gates,}Gate-$tag(0.5)"
done
if [ "$REP" = 1 ]; then                       # +rep exists for the 28M arms in the registry
  base=("${arms[@]}"); for a in "${base[@]}"; do case "$a" in Timestral-28M*) arms+=("$a+rep");; esac; done
fi
if [ "${WARP:-0}" = 1 ]; then                 # laplace re-weighted by the learned head (skaters benchmarks/warp_arm.py); heads from warp.py ladder
  export WARP_HEADS="${WARP_HEADS:-$SKATERS/benchmarks/warp_heads/warp_${CORPUS}${W_TAG:-_h1000}_}"   # trained by skaters benchmarks/warp_train.py
  WARP_ARMS="Warp-R1,Warp-R2a,Warp-R2b${gates:+,$gates}"          # one process for all three: laplace + Timestral passes shared per series
fi
cd "$SKATERS" || exit 1
mkdir -p "benchmarks/$STORE"
export PYTHONPATH=src:benchmarks FM_DEVICE=cpu TIMESTRAL_FT="$list" OMP_NUM_THREADS="${THREADS:-4}"
for arm in "${arms[@]}"; do
  echo "=== $(date '+%T') $arm on $CORPUS [$STORE] (valid families, skip $SKIP, take $MAXS)"
  ARM_METHODS="$arm" ARM_CORPUS="$CORPUS" ARM_SPLIT=valid ARM_SKIP="$SKIP" ARM_MAX="$MAXS" ARM_REGIME=econ \
  PRED_OUT="benchmarks/$STORE/${arm}__${CORPUS}.csv" "$PY" -u benchmarks/run_arm.py | tail -1
done
if [ -n "$WARP_ARMS" ]; then
  echo "=== $(date '+%T') $WARP_ARMS on $CORPUS [$STORE] (valid families, skip $SKIP, take $MAXS)"
  ARM_METHODS="$WARP_ARMS" ARM_CORPUS="$CORPUS" ARM_SPLIT=valid ARM_SKIP="$SKIP" ARM_MAX="$MAXS" ARM_REGIME=econ \
  PRED_OUT="benchmarks/$STORE/Warp__${CORPUS}.csv" "$PY" -u benchmarks/run_arm.py | tail -1
fi
