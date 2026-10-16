#!/bin/bash
#SBATCH -A mithuna
#SBATCH -p gb10
#SBATCH --gres=gpu:1
#SBATCH -c 20
#SBATCH -t 01:30:00
#SBATCH -J ev-launch
#SBATCH -o /home/gopal21/AI_ECE_Tutor/Model_Benchmarks/sweep/logs/%x-%j.out
#
# One server launch = one job: start vLLM for (checkpoint, MTP depth) -> for each kind and level:
# warm-up, closed-loop run at 8 students, run_meta + summary -> server_meta.json -> stop.
#
#   sweep/submit.sh -J ev-ornith9b-bf16-base-mtp0 -t 01:30:00 sweep/launch.sbatch \
#       ornith9b-bf16-base 0 pilot,mtpcheck off,low,medium,high evals/placeholder.jsonl
#
# Args: KEY K [KINDS=eval] [LEVELS=off,low,medium,high] [EVAL_FILE=evals/placeholder.jsonl]
# Env:  OPTION=tools|cap8k|bo3  SAMPLING=card  SEEDS=3  CONC=8  LIMIT=N  RUN_EVAL_ARGS="..."
#       PASSES="run_eval args;run_eval args" (extra runs on the same server, after the main one)
#       EXTRA_SERVE_ARGS="..." (vllm flags)  TOOL_PARSER=...  STARTUP_TIMEOUT_S=1800
set -uo pipefail
KEY=${1:?usage: launch.sbatch KEY K [KINDS] [LEVELS] [EVAL_FILE]}
K=${2:?usage: launch.sbatch KEY K [KINDS] [LEVELS] [EVAL_FILE]}
KINDS=${3:-eval}
LEVELS=${4:-off,low,medium,high}
EVAL=${5:-evals/placeholder.jsonl}
ROOT=${SWEEP_ROOT:-/home/gopal21/AI_ECE_Tutor/Model_Benchmarks}
cd "$ROOT" || exit 1
# shellcheck source=serve_lib.sh
source sweep/serve_lib.sh

OPTION=${OPTION:-}
TOOLS=""; [[ "$OPTION" == tools ]] && TOOLS=tools
SERVER_DIR=${RESULTS_ROOT:-results}/servers/${KEY}.mtp${K}${OPTION:+.$OPTION}-${SLURM_JOB_ID:-$$}
sweep_serve_start "$KEY" "$K" "$SERVER_DIR" $TOOLS || exit 2
if ! sweep_serve_wait; then
  ./ctr python -m sweep.serverstats "$SWEEP_SERVER_DIR" >/dev/null 2>&1
  exit 3
fi

ARGS=(--server-dir "$SWEEP_SERVER_DIR" --base-url "$SWEEP_BASE_URL" --ckpt "$KEY" --k "$K"
      --kinds "$KINDS" --levels "$LEVELS" --eval-file "$EVAL" --concurrency "${CONC:-8}"
      --results-root "${RESULTS_ROOT:-results}" --budgets "${BUDGETS:-results/budgets.json}"
      --deadline-epoch $(( SWEEP_JOB_END - 600 )))
[[ -n "$OPTION" ]] && ARGS+=(--option "$OPTION")
[[ -n "${SAMPLING:-}" ]] && ARGS+=(--sampling "$SAMPLING")
[[ -n "${SEEDS:-}" ]] && ARGS+=(--seeds "$SEEDS")
[[ -n "${LIMIT:-}" ]] && ARGS+=(--limit "$LIMIT")
[[ -n "${JUDGE:-}" ]] && ARGS+=(--judge "$JUDGE" --judge-base-url "${JUDGE_BASE_URL:?JUDGE needs JUDGE_BASE_URL}")
# shellcheck disable=SC2086
./ctr python -m sweep.run_eval "${ARGS[@]}" ${RUN_EVAL_ARGS:-}
RC=$?
# Extra passes on the same server: PASSES="--kinds smoke --levels low --concurrency 1;..." (each
# is appended to the main arguments, so its flags override them).
IFS=';' read -r -a EXTRA_PASSES <<< "${PASSES:-}"
for pass in "${EXTRA_PASSES[@]}"; do
  [[ -z "${pass// }" ]] && continue
  echo "== extra pass: $pass"
  # shellcheck disable=SC2086
  ./ctr python -m sweep.run_eval "${ARGS[@]}" ${RUN_EVAL_ARGS:-} $pass || RC=$?
done
# Measure capacity before this server exits, using the same checkpoint and eval inputs.
STRESS_ARGS=(--server-dir "$SWEEP_SERVER_DIR" --base-url "$SWEEP_BASE_URL" --ckpt "$KEY" --k "$K"
             --levels "$LEVELS" --eval-file "$EVAL" --results-root "${RESULTS_ROOT:-results}"
             --budgets "${BUDGETS:-results/budgets.json}"
             --questions-per-student "${QUESTIONS_PER_STUDENT:-5}" --max-students "${MAX_STUDENTS:-256}"
             --latency-target "${LATENCY_TARGET:-${LATENCY_TARGET_S:-30}}"
             --deadline-epoch "$(( SWEEP_JOB_END - 300 ))")
[[ -n "$OPTION" ]] && STRESS_ARGS+=(--option "$OPTION")
if [[ "$RC" == 0 && "${STRESS:-0}" == 1 ]]; then
  ./ctr python -m sweep.stress "${STRESS_ARGS[@]}" || RC=$?
fi
if [[ "$RC" == 0 && "${STRESS_EXTRA:-0}" == 1 ]]; then
  ./ctr python -m sweep.stress "${STRESS_ARGS[@]}" --arrival open \
    --request-rates "${REQUEST_RATES:-0.25,0.5,1,2}" --duration "${ARRIVAL_DURATION:-60}" || RC=$?
  for context_tokens in 2048 8192; do
    ./ctr python -m sweep.stress "${STRESS_ARGS[@]}" --context-tokens "$context_tokens" || RC=$?
  done
fi
sweep_serve_stop
./ctr python -m sweep.serverstats "$SWEEP_SERVER_DIR"
echo "== $(date -Is) done rc=$RC"
exit $RC
