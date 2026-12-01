#!/usr/bin/env bash
# Apply the kequalsone changes to a skaters checkout pinned at the base commit (see docs/reproduce.md).
#   SKATERS=~/github/skaters scoring/apply_overlay.sh
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"; SK="${SKATERS:-$HOME/github/skaters}"; BASE=6210304abe677efd56db580c821223efe2d49118
cd "$SK"
git cat-file -e "$BASE^{commit}" 2>/dev/null || { echo "skaters checkout lacks $BASE (fetch origin study/nn-orbit)"; exit 1; }
[ "$(git rev-parse HEAD)" = "$BASE" ] || { echo "check out $BASE first: git checkout --detach $BASE"; exit 1; }
git apply --check "$HERE/skaters_overlay/tracked.patch" && git apply "$HERE/skaters_overlay/tracked.patch"
cp -R "$HERE/skaters_overlay/benchmarks/." benchmarks/
cp -R "$HERE/skaters_overlay/tests/." tests/
echo "applied: tracked.patch + new benchmarks/ and tests/ files"
