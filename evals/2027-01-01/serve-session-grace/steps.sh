#!/usr/bin/env bash
set -euo pipefail
root=$(git -C "$PWD" rev-parse --show-toplevel)
cd "$root"
base=107ff0c6954ec1885970a2fda50bfec1cc302f5d
python=$(command -v python3)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
git -C "$root" archive "$base" serve | tar -xf - -C "$tmp"
cp serve/tests/test_parallel.py "$tmp/serve/tests/"
cases=(
  serve.tests.test_parallel.SessionAffinity.test_recent_slots_wait_only_for_requests_without_a_session
  serve.tests.test_parallel.SessionAffinity.test_sessionless_claim_detaches_both_sides_of_the_previous_binding
  serve.tests.test_parallel.ParallelService.test_sessionless_admission_rechecks_an_idle_slot_without_a_notification
  serve.tests.test_parallel.SessionAffinity.test_grace_starts_after_the_cancelled_slot_drains
  serve.tests.test_parallel.SessionAffinity.test_late_drain_leaves_replacement_slots_untouched
)
run() {
    (cd "$1" && PYTHONPATH= "$python" -B -m unittest -v "${cases[@]}") 2>"$tmp/results" >/dev/null
}
show() {
    sed -E 's@File ".*/(serve/tests/|unittest/)@File "\1@' "$tmp/results"
    grep -q '^Ran 5 tests ' "$tmp/results"
}
echo "Base: $base with these tests"
rc=0
run "$tmp" || rc=$?
show
[[ $rc == 1 ]]
grep -Fxq 'FAILED (failures=5)' "$tmp/results"
echo 'Candidate'
run "$root"
show
grep -Fxq OK "$tmp/results"
