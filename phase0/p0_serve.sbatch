#!/bin/bash
#SBATCH -A mithuna
#SBATCH -p gb10
#SBATCH --gres=gpu:1
#SBATCH -c 20
#SBATCH -t 01:30:00
#SBATCH -J p0
#SBATCH -o /home/gopal21/AI_ECE_Tutor/Model_Benchmarks/phase0/logs/%x-%j.out
#
# Phase 0 / Gate 1 checks. One job runs several vLLM server launches back to back on one GB10 node.
#   sbatch -J p0-ornith  -t 01:15:00 phase0/p0_serve.sbatch ornith     # bf16 9B: MTP k=0..3, budgets
#   sbatch -J p0-swift   -t 01:45:00 phase0/p0_serve.sbatch swift27b   # ukisai NVFP4 27B: CUTLASS vs Marlin, MTP, budgets
#   (the ornith suite also runs the synthetic 2-layer-MTP launches copy,corrupt,copy_mm,corrupt_mm; phase0/make_mtp2.py)
# Optional 2nd arg: comma list of launch names to run (default all in the suite).
# Results: phase0/runs/<suite>-<jobid>/<launch>/{vllm_server.log,serve_cmd.txt,*.jsonl,*.metrics.json,perf_*.csv}
# GB10 workarounds (expandable segments, eager safetensors, <=0.85 util) as in loadgen/serve_loadgen.sbatch.
set -uo pipefail

SUITE=${1:?usage: p0_serve.sbatch ornith|swift27b [launch,...]}
ONLY=${2:-}
ROOT=/home/gopal21/AI_ECE_Tutor/Model_Benchmarks
P0=$ROOT/phase0
SCR=/scratch/rowdy/gopal21/gb10_sweep/phase0
cd "$ROOT" || exit 1
RUN=$P0/runs/${SUITE}-${SLURM_JOB_ID}
mkdir -p "$RUN"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True       # GB10 workaround A
export VLLM_CACHE_ROOT=/tmp/gopal21-vllm-cache-$SLURM_JOB_ID  # shared by this job's launches only
export MAX_JOBS=${MAX_JOBS:-6}
STARTUP_TIMEOUT_S=${STARTUP_TIMEOUT_S:-1500}
PORT=$(( 20000 + SLURM_JOB_ID % 20000 ))
BASE=http://127.0.0.1:$PORT
JOB_END=$(date -d "$(scontrol show job "$SLURM_JOB_ID" | grep -o 'EndTime=[^ ]*' | cut -d= -f2)" +%s)
CL=(./ctr python "$P0/p0_client.py")

SPID=""
descendants() { local c; for c in $(pgrep -P "$1" 2>/dev/null); do echo "$c"; descendants "$c"; done; }
stop_server() {
  # Job 825: killing only the ./ctr pid left the EngineCore process holding ~45 GiB, so the next launch
  # failed vLLM's free-memory check. Signal the whole process tree, then wait for the memory to come back.
  local pids="" step=""
  [[ -n "${STEPNAME:-}" ]] && step=$(squeue -h -s -j "$SLURM_JOB_ID" -o "%i %j" | awk -v n="$STEPNAME" '$2==n{print $1}')
  [[ -n "$step" ]] && scancel --signal=INT "$step" 2>/dev/null
  [[ -n "$SPID" ]] && pids="$SPID $(descendants "$SPID")"
  [[ -n "$pids" && -z "$step" ]] && kill -INT $pids 2>/dev/null
  for _ in $(seq 1 60); do
    local alive=0; for p in $pids; do kill -0 "$p" 2>/dev/null && alive=1; done
    (( alive )) || break; sleep 1
  done
  [[ -n "$step" ]] && scancel "$step" 2>/dev/null && sleep 10
  [[ -n "$pids" ]] && kill -9 $pids 2>/dev/null
  pkill -u "$USER" -f "vllm serve .*--port $PORT" 2>/dev/null
  pkill -u "$USER" -f "VLLM::EngineCore" 2>/dev/null   # this node's GPU is ours alone (gres gpu:1)
  SPID=""; STEPNAME=""
  for _ in $(seq 1 120); do
    local avail; avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]] && (( avail >= 108 )) && break
    sleep 2
  done
  local avail; avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  echo "== $(date -Is) server stopped; MemAvailable $avail GiB"
  if (( avail < 100 )); then
    # Jobs 825/826: memory (weights + KV) stayed in use after the server exited. Record what holds it,
    # try a harder kill, and skip further launches in this job if it does not come back.
    { echo "-- ps"; ps -u "$USER" -o pid,ppid,stat,etime,rss,args --sort=-rss | cut -c1-200 | head -25
      echo "-- nvidia-smi apps"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv 2>&1
      echo "-- meminfo"; grep -E "MemTotal|MemFree|MemAvailable|^Cached|Shmem:|Unevictable|Mlocked|AnonPages" /proc/meminfo
      echo "-- shm/tmp"; df -h /dev/shm /tmp 2>&1 | tail -2; } > "$RUN/mem_diag_$(date +%H%M%S).txt" 2>&1
    pkill -9 -u "$USER" -f "vllm" 2>/dev/null; sleep 30
    avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    echo "== after pkill -9 vllm: MemAvailable $avail GiB"
    (( avail < 100 )) && MEM_BAD=1
  fi
}
MEM_BAD=0
cleanup() { stop_server; rm -rf "$VLLM_CACHE_ROOT"; }
trap cleanup EXIT
trap 'exit 143' TERM INT

# launch NAME MODEL_PATH SERVED_NAME [extra vllm args...]  -> starts server, sets D (launch dir); returns 1 on failure
launch() {
  local name=$1 model=$2 served=$3; shift 3
  D=$RUN/$name; mkdir -p "$D"
  if (( MEM_BAD )); then echo "== $name: skipped, memory not released by the previous launch"; return 1; fi
  local args=(--served-model-name "$served" --host 127.0.0.1 --port "$PORT"
    --max-model-len 12288 --language-model-only
    --kv-cache-memory-bytes "${KV_BYTES:-16G}" --gpu-memory-utilization 0.75
    --safetensors-load-strategy eager --no-enable-prefix-caching
    --reasoning-parser qwen3 --seed 0 "$@")
  { printf 'HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=%s ' "$PYTORCH_CUDA_ALLOC_CONF"
    printf '%q ' ./ctr vllm serve "$model" "${args[@]}"; echo; } > "$D/serve_cmd.txt"
  echo "== $(date -Is) launch $name: $(cat "$D/serve_cmd.txt")"
  local t0; t0=$(date +%s)
  if [[ ${P0_SRUN:-1} == 1 ]]; then
    # Each server is its own Slurm step, so Slurm tears down its cgroup when it stops (test for the
    # memory that stayed held after in-job relaunches in jobs 825/826/832).
    STEPNAME="p0srv-$name"
    srun --overlap -n1 -N1 --gres=gpu:1 -c 16 -J "$STEPNAME" \
      ./ctr vllm serve "$model" "${args[@]}" </dev/null > "$D/vllm_server.log" 2>&1 &
  else
    STEPNAME=""
    ./ctr vllm serve "$model" "${args[@]}" </dev/null > "$D/vllm_server.log" 2>&1 &
  fi
  SPID=$!
  while true; do
    if ! kill -0 "$SPID" 2>/dev/null; then echo "== $name: server exited during startup"; tail -n 25 "$D/vllm_server.log"; SPID=""; return 1; fi
    curl -sf -o /dev/null "$BASE/health" && break
    if (( $(date +%s) - t0 > STARTUP_TIMEOUT_S || $(date +%s) > JOB_END - 300 )); then
      echo "== $name: startup timeout"; tail -n 25 "$D/vllm_server.log"; stop_server; return 1; fi
    sleep 2
  done
  echo "== $(date -Is) $name ready after $(( $(date +%s) - t0 )) s"
  echo "startup_s=$(( $(date +%s) - t0 ))" > "$D/startup.txt"
  # kernel / spec-decode / reasoning lines worth keeping
  grep -E "NVFP4 GEMM|for NVFP4|linear backend override|FP8.*(kernel|Kernel)|Using .*Kernel|Marlin|CUTLASS|[Ss]peculat|MTP|mtp|[Dd]raft|[Rr]easoning|Model loading took|KV cache|num_nextn|n_predict" \
    "$D/vllm_server.log" | cut -c1-400 | sort -u > "$D/key_log_lines.txt"
  curl -s "$BASE/metrics" > "$D/metrics_start.txt"
  return 0
}
want() { [[ -z "$ONLY" || ",$ONLY," == *",$1,"* ]]; }
left() { (( $(date +%s) < JOB_END - ${1:-300} )); }
mtp() { echo "--speculative-config={\"method\":\"mtp\",\"num_speculative_tokens\":$1}"; }

answers() {  # answers LABEL EXTRA_JSON [client args...]
  local label=$1 extra=$2; shift 2
  "${CL[@]}" answers --base-url "$BASE" --model "$SERVED" --out "$D/answers_$label.jsonl" --label "$label" \
    --extra "$extra" "$@" 2>&1 | tee -a "$D/client.log"
}
budget() {   # budget LABEL EXTRA_JSON [client args...]
  local label=$1 extra=$2; shift 2
  "${CL[@]}" budget --base-url "$BASE" --model "$SERVED" --out "$D/budget_$label.jsonl" --label "$label" \
    --extra "$extra" "$@" 2>&1 | tee -a "$D/client.log"
}
perf() {     # loadgen kernel comparison: fixed 256-token outputs, ~2k prompts, conc 1 then 8
  ./ctr python loadgen/loadgen.py --base-url "$BASE/v1" --model "$SERVED" --engine "$SERVED-$1" --mode closed \
    --workloads ctx2k --conc 1 --per-cell 6 --thinking off --ignore-eos --max-tokens 256 --warmup 2 \
    --out "$D/perf_$1.csv" 2>&1 | tail -n 5 | tee -a "$D/client.log"
  ./ctr python loadgen/loadgen.py --base-url "$BASE/v1" --model "$SERVED" --engine "$SERVED-$1" --mode closed \
    --workloads ctx2k --conc 8 --per-cell 16 --thinking off --ignore-eos --max-tokens 256 --warmup 0 \
    --out "$D/perf_$1.csv" 2>&1 | tail -n 5 | tee -a "$D/client.log"
}
end_launch() { curl -s "$BASE/metrics" > "$D/metrics_end.txt"; stop_server; }

THINK_OFF='{"chat_template_kwargs":{"enable_thinking":false}}'
THINK_ON='{"chat_template_kwargs":{"enable_thinking":true}}'
BUDGET_IDS=(--ids concept_02_decoupling_cap numeric_01_rc_time_constant)

echo "== $(date -Is) job=$SLURM_JOB_ID node=$(hostname) suite=$SUITE end=$(date -d @"$JOB_END" -Is)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader > "$RUN/gpu.txt" 2>&1

case "$SUITE" in
ornith)
  M=ukisai/Swift-1.5-Ornith-9B; SERVED=ornith9b; TOKZ=$M
  for k in 0 1 2 3; do
    want "k$k" || continue; left 900 || break
    if (( k == 0 )); then launch k0 "$M" "$SERVED" || continue
    else launch "k$k" "$M" "$SERVED" "$(mtp $k)" || continue; fi
    answers on "$THINK_ON" --max-tokens 3072
    RAW=(); (( k == 0 || k == 3 )) && RAW=(--raw-check --tokenizer "$TOKZ")
    budget on "$THINK_ON" "${BUDGET_IDS[@]}" --budgets 32 256 --max-tokens 1536 "${RAW[@]}"
    end_launch
  done
  # check 6 (stretch): synthetic 2-layer-MTP variants from phase0/make_mtp2.py, k=2, 5 questions each
  for v in copy corrupt copy_mm corrupt_mm; do
    want "$v" || continue; left 600 || break
    launch "mtp2_$v" "$SCR/ornith9b-mtp2-$v" "$SERVED" "$(mtp 2)" || continue
    answers on "$THINK_ON" --max-tokens 3072 --n-per-cat 1
    end_launch
  done
  # control: k0 again in a fresh launch, 5 of the 10 questions (is k0 itself reproducible across launches?)
  if want k0c && left 900 && launch k0c "$M" "$SERVED"; then
    answers on "$THINK_ON" --max-tokens 3072 --n-per-cat 1
    end_launch
  fi
  # remedy test: VLLM_BATCH_INVARIANT=1, thinking off, k=0 vs k=1
  for k in 0 1; do
    want "bi_k$k" || continue; left 900 || break
    export VLLM_BATCH_INVARIANT=1
    if (( k == 0 )); then launch bi_k0 "$M" "$SERVED"; else launch bi_k1 "$M" "$SERVED" "$(mtp 1)"; fi && {
      answers off "$THINK_OFF" --max-tokens 2048; end_launch; }
    unset VLLM_BATCH_INVARIANT
  done ;;
swift27b)
  M=ukisai/Swift-1.5-Qwen3.8-27b-NVFP4; SERVED=swift27b-nvfp4-ukisai; TOKZ=$M
  if want cutlass_k0 && left 1200 && launch cutlass_k0 "$M" "$SERVED"; then
    perf cutlass
    answers off "$THINK_OFF" --max-tokens 2048
    budget xhigh '{}' "${BUDGET_IDS[@]}" --budgets 64 256 --max-tokens 1536 --raw-check --tokenizer "$TOKZ"
    end_launch
  fi
  if want marlin_k0 && left 1200 && launch marlin_k0 "$M" "$SERVED" \
      --kernel-config '{"linear_backend_per_quant":{"nvfp4_w4a4":"marlin"}}'; then
    perf marlin
    end_launch
  fi
  for k in 1 2 3; do
    want "k$k" || continue; left 900 || break
    launch "k$k" "$M" "$SERVED" "$(mtp $k)" || continue
    answers off "$THINK_OFF" --max-tokens 2048
    budget xhigh '{}' "${BUDGET_IDS[@]}" --budgets 64 256 --max-tokens 1536
    end_launch
  done ;;
*) echo "unknown suite $SUITE"; exit 2 ;;
esac
echo "== $(date -Is) done"
