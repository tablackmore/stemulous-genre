#!/usr/bin/env bash
# Run the test gate locally and print a per-stage timing table.
#
#   scripts/time-gate.sh              # uses .venv/bin/python when present, else python3
#   PYTHON=/path/to/python scripts/time-gate.sh
#
# This repo has no .github/workflows; the gate is `pytest` (README setup, pyproject testpaths).
# pytest's own 10 slowest tests are printed above the table. Exit status is non-zero if a
# stage failed. Works with macOS's bash 3.2 (no associative arrays, no GNU date).
set -u
cd "$(dirname "$0")/.."

if [ -z "${PYTHON:-}" ]; then
  if [ -x .venv/bin/python ]; then PYTHON=.venv/bin/python; else PYTHON=python3; fi
fi

now() { "$PYTHON" -c 'import time; print("%.3f" % time.time())'; }

names=()
secs=()
stats=()
failed=0

stage() {
  local name="$1"
  shift
  echo "==> $name: $*" >&2
  local start end
  start=$(now)
  if "$@" >&2; then
    stats+=("ok")
  else
    stats+=("FAIL")
    failed=1
  fi
  end=$(now)
  names+=("$name")
  secs+=("$("$PYTHON" -c 'import sys; print("%.1f" % (float(sys.argv[2]) - float(sys.argv[1])))' "$start" "$end")")
}

# Collection alone = interpreter start + importing torch/torchaudio/sklearn and the test
# modules: the fixed cost every run pays before the first test.
stage "pytest collect (imports)" "$PYTHON" -m pytest -q --collect-only
stage "pytest" "$PYTHON" -m pytest -q --durations=10

total=$("$PYTHON" -c 'import sys; print("%.1f" % sum(float(x) for x in sys.argv[1:]))' "${secs[@]}")
echo
printf '%-26s %9s  %s\n' "stage" "seconds" "status"
printf '%-26s %9s  %s\n' "--------------------------" "-------" "------"
i=0
while [ "$i" -lt "${#names[@]}" ]; do
  printf '%-26s %9s  %s\n' "${names[$i]}" "${secs[$i]}" "${stats[$i]}"
  i=$((i + 1))
done
printf '%-26s %9s\n' "total" "$total"
exit "$failed"
