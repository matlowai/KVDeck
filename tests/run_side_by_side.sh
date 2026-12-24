#!/usr/bin/env bash
# The whole test suite in N parts at the same time, split by file: tests/run_side_by_side.sh [N]. Ends with 1 if anything failed.
# Files that hold a time to a few milliseconds run alone, after the others.
set -uo pipefail
cd "$(dirname "$0")/.."
n=${1:-4}; out=$(mktemp -d); pids=(); bad=0
find tests -name "test_*.py" | sort > "$out/all"
xargs grep -lE "assertLess\(.*(_ms|latenc)|assert \w+_ms <|straggler_count|import_ratio\(" < "$out/all" > "$out/alone"
grep -vxFf "$out/alone" "$out/all" > "$out/together"

show() {
  echo "== $1"; cat "$out/$2"
  # On GitHub the names of failed tests also go on the page of the run, which everybody can read. The log needs a login.
  [ -z "${GITHUB_ACTIONS:-}" ] || grep -E "^(FAILED|ERROR) |^E  |TEST_SEED" "$out/$2" | cut -c1-300 | head -9 | sed 's/^/::error::/'
}

for ((i = 0; i < n; i++)); do
  awk -v n="$n" -v i="$i" 'NR % n == i' "$out/together" | xargs python -m pytest -q --durations=5 > "$out/$i" 2>&1 &
  pids+=($!)
done
for i in "${!pids[@]}"; do
  wait "${pids[$i]}" || bad=1
  show "part $((i + 1)) of $n" "$i"
done
xargs python -m pytest -q --durations=5 < "$out/alone" > "$out/last" 2>&1 || bad=1
show "$(wc -l < "$out/alone") files with tight times, alone" last
exit $bad
