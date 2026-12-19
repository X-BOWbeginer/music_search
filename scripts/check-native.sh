#!/usr/bin/env bash
# Compare native retrieval on the original feature grid with the archived runs.
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -f -- "$work/reference.csv" "$work/test.idx" "$work/test.idx.tmp" "$work/actual.csv"; rmdir "$work"' EXIT
gzip -dc results/rank_study/rankings.csv.gz > "$work/reference.csv"
bin=./build/music-search

check_model() {
  local pool=$1 variant=$2 seed=$3 weights=$4
  "$bin" build --method "$weights" --index "$work/test.idx"
  "$bin" benchmark --index "$work/test.idx" --output "$work/actual.csv"
  awk -F, -v pool="$pool" -v variant="$variant" -v seed="$seed" '
    function abs(x) { return x < 0 ? -x : x }
    NR == FNR {
      if ($1 != seed || $2 != pool || $3 != variant) next
      key = $4 SUBSEP $5
      expected[key] = $6 FS $7 FS $8
      score[key] = $9
      target[key] = $10
      start[key] = $11
      end_time[key] = $12
      next
    }
    FNR > 1 {
      key = $1 SUBSEP $2
      if (!(key in expected) || expected[key] != $3 FS $4 FS $5 ||
          abs($8 - start[key]) > 1e-6 || abs($9 - end_time[key]) > 1e-6 ||
          abs($6 - score[key]) > 1e-6 || abs($7 - target[key]) > 1e-6) {
        print "Mismatch", pool, variant, seed, $1, $2 > "/dev/stderr"
        failed = 1
      }
      delete expected[key]
      ++count
    }
    END {
      if (failed || count != 1600 || length(expected)) exit 1
      print "PASS", pool, variant, seed, count
    }' "$work/reference.csv" "$work/actual.csv"
}

for pool in filtered all; do
  frozen=frozen
  if [[ "$pool" == all ]]; then frozen=frozen_all; fi
  check_model "$pool" C-L9 0 "$frozen"
  check_model "$pool" dense 42 "rank_$pool"
  if [[ "${1:-}" == --all-seeds ]]; then
    for seed in 123 2026; do
      check_model "$pool" dense "$seed" "data/rank_study/${pool}_${seed}_dense.npz"
    done
  fi
done
