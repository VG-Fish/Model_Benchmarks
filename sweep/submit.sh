#!/bin/bash
# sbatch with the team's GPU etiquette (sweep/CONTRACTS.md "Running on rowdy"): refuses when the
# user has 4+ jobs queued or this feature (ev- jobs) already has one. Run on rowdy from the repo root.
#   sweep/submit.sh -J ev-<what> [-t HH:MM:SS] sweep/launch.sbatch KEY K KINDS LEVELS [evals/placeholder.jsonl]
set -euo pipefail
cd "$(dirname "$0")/.."
n=$(squeue -u "$USER" -h | wc -l)
prefix=${SWEEP_JOB_PREFIX:-ev-}
mine=$(squeue -u "$USER" -h -o %j | awk -v prefix="$prefix" 'index($0, prefix) == 1 { n++ } END { print n+0 }')
if (( n >= 4 )); then echo "submit: $n jobs queued for $USER (limit 4); wait" >&2; exit 1; fi
if (( mine >= 1 )); then echo "submit: a $prefix job is already queued; one at a time" >&2; exit 1; fi
mkdir -p sweep/logs
exec sbatch "$@"
