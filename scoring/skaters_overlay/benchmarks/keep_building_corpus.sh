#!/usr/bin/env bash
# Keep building the offline corpus caches until they stop growing. Safe to stop and restart.
#
#   FRED_API_KEY=... benchmarks/keep_building_corpus.sh
#   ARMS="weekly monthly daily" LIMITS="2000 4000 8000 12000" benchmarks/keep_building_corpus.sh
#
# Why this is resumable: fred.py caches every series it fetches under benchmarks/data/, so a
# restart re-enumerates (cheap) but does not re-download. enlarge_corpus_cache.py is
# append-only and replaces the cache file atomically, so a kill never leaves a partial file.
# A pass that fails (rate limit, network) is retried after a pause. Each pass raises the limit.
#
# Progress: benchmarks/preds/_corpus_<arm>.jsonl line counts; log in benchmarks/preds/build.log.
set -u
cd "$(dirname "$0")/.."
: "${FRED_API_KEY:?set FRED_API_KEY (it is in ~/.zshenv on this machine)}"

ARMS="${ARMS:-weekly monthly daily}"
LIMITS="${LIMITS:-2000 4000 8000 12000}"
export CORPUS_FETCH_DELAY="${CORPUS_FETCH_DELAY:-0.3}"   # FRED rate limit: stay under it
export PYTHONPATH="src:benchmarks"
PY="${PYTHON:-python3}"

mkdir -p benchmarks/data benchmarks/preds
LOG=benchmarks/preds/build.log
count() { [ -f "benchmarks/preds/_corpus_$1.jsonl" ] && wc -l < "benchmarks/preds/_corpus_$1.jsonl" | tr -d ' ' || echo 0; }

for limit in $LIMITS; do
  for arm in $ARMS; do
    attempt=0
    while true; do
      before=$(count "$arm")
      echo "$(date '+%F %T') [$arm] limit=$limit attempt=$attempt have=$before" | tee -a "$LOG"
      if CORPUS_ARMS="$arm" CORPUS_LIMIT="$limit" "$PY" benchmarks/enlarge_corpus_cache.py >> "$LOG" 2>&1; then
        echo "$(date '+%F %T') [$arm] limit=$limit done: $before -> $(count "$arm")" | tee -a "$LOG"
        break
      fi
      attempt=$((attempt + 1))
      pause=$((60 * attempt)); [ "$pause" -gt 600 ] && pause=600
      echo "$(date '+%F %T') [$arm] pass failed; retry in ${pause}s" | tee -a "$LOG"
      sleep "$pause"
    done
  done
done
echo "$(date '+%F %T') finished all limits: $LIMITS" | tee -a "$LOG"
for arm in $ARMS; do echo "  $arm: $(count "$arm") series"; done
