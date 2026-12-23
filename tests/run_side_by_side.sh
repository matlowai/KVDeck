#!/usr/bin/env bash
# The whole test suite in N parts at the same time, split by file: tests/run_side_by_side.sh [N]. Ends with 1 if anything failed.
set -uo pipefail
cd "$(dirname "$0")/.."
n=${1:-4}; out=$(mktemp -d); pids=(); bad=0
for ((i = 0; i < n; i++)); do
  find tests -name "test_*.py" | sort | awk -v n="$n" -v i="$i" 'NR % n == i' | xargs python -m pytest -q --durations=5 > "$out/$i" 2>&1 &
  pids+=($!)
done
for i in "${!pids[@]}"; do
  wait "${pids[$i]}" || bad=1
  echo "== part $((i + 1)) of $n"; cat "$out/$i"
  # On GitHub the names of failed tests also go on the page of the run, which everybody can read. The log needs a login.
  [ -z "${GITHUB_ACTIONS:-}" ] || grep -E "^(FAILED|ERROR) |^E  |TEST_SEED" "$out/$i" | cut -c1-300 | head -9 | sed 's/^/::error::/'
done
exit $bad
