#!/bin/bash
#SBATCH -A mithuna
#SBATCH -p gb10
#SBATCH --gres=gpu:1
#SBATCH -c 20
#SBATCH -t 02:00:00
#SBATCH -J st-ramp
#SBATCH -o /home/gopal21/AI_ECE_Tutor/Model_Benchmarks/sweep/logs/%x-%j.out
#
# One server launch and four closed-loop ramps:
#   sbatch sweep/stress.sbatch ornith9b-bf16-base 1 off,low,medium,high evals/placeholder.jsonl
# Frontier-pick supplemental runs (choose the picked reasoning level):
#   sbatch sweep/stress.sbatch KEY K LEVEL EVAL --arrival open --request-rates .25,.5,1,2 --duration 60
#   sbatch sweep/stress.sbatch KEY K LEVEL EVAL --context-tokens 8192
#
# Args: KEY K [LEVELS=off,low,medium,high] [EVAL_FILE=evals/placeholder.jsonl] [stress CLI flags...]
# Env: OPTION=tools|cap8k|bo3 QUESTIONS_PER_STUDENT=5 MAX_STUDENTS=256 LATENCY_TARGET_S=30
#      STRESS_ARGS="..." EXTRA_SERVE_ARGS="..." STARTUP_TIMEOUT_S=1800
# Check squeue before submitting: at most 4 team jobs, at most one st- job per agent.
set -uo pipefail
KEY=${1:?usage: stress.sbatch KEY K [LEVELS] [EVAL_FILE] [stress flags...]}
K=${2:?usage: stress.sbatch KEY K [LEVELS] [EVAL_FILE] [stress flags...]}
LEVELS=${3:-off,low,medium,high}
EVAL=${4:-evals/placeholder.jsonl}
ROOT=${SWEEP_ROOT:-/home/gopal21/AI_ECE_Tutor/Model_Benchmarks}
cd "$ROOT" || exit 1
# shellcheck source=serve_lib.sh
source sweep/serve_lib.sh
OPTION=${OPTION:-}
TOOLS=""
[[ "$OPTION" == tools ]] && TOOLS=tools
SERVER_DIR=results/servers/${KEY}.mtp${K}${OPTION:+.$OPTION}-stress-${SLURM_JOB_ID:-$$}
sweep_serve_start "$KEY" "$K" "$SERVER_DIR" "$TOOLS" || exit 2
if ! sweep_serve_wait; then
  ./ctr python -m sweep.serverstats "$SWEEP_SERVER_DIR" >/dev/null 2>&1
  exit 3
fi
ARGS=(--server-dir "$SWEEP_SERVER_DIR" --base-url "$SWEEP_BASE_URL" --ckpt "$KEY" --k "$K"
      --levels "$LEVELS" --eval-file "$EVAL" --questions-per-student "${QUESTIONS_PER_STUDENT:-5}"
      --max-students "${MAX_STUDENTS:-256}" --latency-target "${LATENCY_TARGET_S:-30}"
      --deadline-epoch "$(( SWEEP_JOB_END - 300 ))")
[[ -n "$OPTION" ]] && ARGS+=(--option "$OPTION")
read -r -a EXTRA_STRESS_ARGS <<< "${STRESS_ARGS:-}"
./ctr python -m sweep.stress "${ARGS[@]}" "${EXTRA_STRESS_ARGS[@]}" "${@:5}"
RC=$?
sweep_serve_stop
./ctr python -m sweep.serverstats "$SWEEP_SERVER_DIR"
echo "== $(date -Is) stress done rc=$RC"
exit "$RC"
