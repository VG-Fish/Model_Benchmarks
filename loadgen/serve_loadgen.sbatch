#!/bin/bash
#SBATCH -A mithuna
#SBATCH -p gb10
#SBATCH --gres=gpu:1
#SBATCH -c 20
#SBATCH -t 03:00:00
#SBATCH -J lg
#SBATCH -o /home/gopal21/AI_ECE_Tutor/Model_Benchmarks/loadgen/logs/%x-%j.out
#
# Serve one model with vLLM on a GB10 node and run the Task 1 load matrix on it with loadgen.py.
#   sbatch -J lg-qwen35-9b serve_loadgen.sbatch qwen35-9b
#   sbatch -J lg-smoke -t 00:45:00 serve_loadgen.sbatch qwen35-9b smoke
# Profiles: full (default) = closed 2k/4k/8k x conc 1/4/8 x 20, open 4 rates x 25 arrivals per
# workload, then a thinking-on probe; smoke = a few requests per cell to validate the pipeline.
# GB10 workarounds (expandable segments, eager safetensors, <=0.85 util) come from
# quant_qlora/quant_compare/deployment_note.md section 3.
set -uo pipefail

KEY=${1:?usage: serve_loadgen.sbatch <model key> [full|smoke]}
PROFILE=${2:-full}
ROOT=/home/gopal21/AI_ECE_Tutor/Model_Benchmarks
LG=$ROOT/loadgen
QC=$ROOT/quant_qlora/quant_compare
RESHARD=/home/gopal21/.cache/task4_reshard
cd "$ROOT" || exit 1

# key -> HF id | local path ("" = load the HF id) | reasoning parser
case "$KEY" in
  qwen35-9b)          MODEL_ID=Qwen/Qwen3.5-9B;                    MODEL_PATH="";                          RP=qwen3 ;;
  swift-ornith-9b)    MODEL_ID=ukisai/Swift-1.5-Ornith-9B;         MODEL_PATH="";                          RP=qwen3 ;;
  swift-qwen38-27b)   MODEL_ID=ukisai/Swift-Qwen3.8-27b;           MODEL_PATH="";                          RP=qwen3 ;;  # v1.0, superseded
  swift15-qwen38-27b) MODEL_ID=ukisai/Swift-1.5-Qwen3.8-27b;       MODEL_PATH="";                          RP=qwen3 ;;
  qwen38-27b-fp8)     MODEL_ID=Qwen/Qwen3.8-27B-FP8;               MODEL_PATH="";                          RP=qwen3 ;;
  qwen36-35b-a3b-fp8) MODEL_ID=Qwen/Qwen3.6-35B-A3B-FP8;           MODEL_PATH="";                          RP=qwen3 ;;
  gemma4-31b)         MODEL_ID=google/gemma-4-31B-it;              MODEL_PATH=$RESHARD/gemma-4-31B-it;      RP=gemma4 ;;
  gemma4-26b-a4b)     MODEL_ID=google/gemma-4-26B-A4B-it;          MODEL_PATH=$RESHARD/gemma-4-26B-A4B-it;  RP=gemma4 ;;
  gemma4-31b-qat)     MODEL_ID=google/gemma-4-31B-it-qat-w4a16-ct; MODEL_PATH="";                          RP=gemma4 ;;
  *) echo "unknown model key $KEY"; exit 2 ;;
esac
MODEL=${MODEL_PATH:-$MODEL_ID}
case "$KEY" in *-a3b*|*-a4b*) MOE=1 ;; *) MOE=0 ;; esac

RUN=$LG/runs/${KEY}-${PROFILE}-${SLURM_JOB_ID}
OUT=$LG/results; [[ $PROFILE == smoke ]] && OUT=$LG/results_smoke
mkdir -p "$RUN" "$OUT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True       # GB10 workaround A
export VLLM_CACHE_ROOT=/tmp/gopal21-vllm-cache-$SLURM_JOB_ID  # cold start every run
# FlashInfer JIT builds run ninja at nproc+2 by default; 22 parallel CUTLASS nvcc jobs next to
# gemma-4-26B-A4B's 48 GiB of weights OOM-killed job 815.
export MAX_JOBS=${MAX_JOBS:-6}
STARTUP_TIMEOUT_S=${STARTUP_TIMEOUT_S:-1800}
PORT=$(( 20000 + SLURM_JOB_ID % 20000 ))
JOB_END=$(date -d "$(scontrol show job "$SLURM_JOB_ID" | grep -o 'EndTime=[^ ]*' | cut -d= -f2)" +%s)

# Identical for every model; only the path and reasoning parser differ. The KV budget is fixed
# so memory is comparable. 32 GiB keeps gemma-4-31B bf16 (58 GiB weights + ~15 GiB runtime at
# startup) about 12 GiB under the 124 GiB pool; 40 GiB measured too close in the qwen35-9b smoke run.
SERVE_ARGS=(
  --served-model-name "$KEY"
  --host 127.0.0.1 --port "$PORT"
  --max-model-len 12288
  --language-model-only
  --kv-cache-memory-bytes "${KV_BYTES:-32G}"
  --gpu-memory-utilization 0.85       # GB10 workaround D: only the startup free-memory check
  --safetensors-load-strategy eager   # GB10 workaround B
  --no-enable-prefix-caching          # measure real prefill; loadgen prompts are unique anyway
  --reasoning-parser "$RP"            # split thinking from the answer in the stream
  --seed 0
)
# shellcheck disable=SC2206
[[ -n "${EXTRA_SERVE_ARGS:-}" ]] && SERVE_ARGS+=(${EXTRA_SERVE_ARGS})

if [[ $PROFILE == smoke ]]; then
  MATRIX=(--per-cell 3 --arrivals 4 --rate-frac 1 --conc 1 4)
  THINK=(--per-cell 2 --conc 2 --max-tokens 512)
else
  MATRIX=(--per-cell 20 --arrivals 25 --rate-frac 0.5 1 1.5 2 --conc 1 4 8)
  THINK=(--per-cell 6 --conc 6 --max-tokens 4096)
fi

SPID=""; SAMPLER=""; POLLER=""
cleanup() {
  [[ -n "$POLLER" ]] && kill "$POLLER" 2>/dev/null
  [[ -n "$SPID" ]] && kill -INT "$SPID" 2>/dev/null
  for _ in $(seq 1 60); do [[ -n "$SPID" ]] && kill -0 "$SPID" 2>/dev/null || break; sleep 1; done
  [[ -n "$SPID" ]] && kill -9 "$SPID" 2>/dev/null
  pkill -u "$USER" -f "vllm serve .*--port $PORT" 2>/dev/null
  [[ -n "$SAMPLER" ]] && kill "$SAMPLER" 2>/dev/null
  pkill -u "$USER" -f "mem_sampler.py --out $RUN" 2>/dev/null
  rm -rf "$VLLM_CACHE_ROOT"
}
trap cleanup EXIT
trap 'exit 143' TERM INT

echo "== $(date -Is) job=$SLURM_JOB_ID node=$(hostname) key=$KEY model=$MODEL_ID path=$MODEL profile=$PROFILE port=$PORT"
echo "== job end $(date -d @"$JOB_END" -Is)"
{ printf 'HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=%s ' "$PYTORCH_CUDA_ALLOC_CONF"
  printf '%q ' ./ctr vllm serve "$MODEL" "${SERVE_ARGS[@]}"; echo; } > "$RUN/serve_cmd.txt"
cat "$RUN/serve_cmd.txt"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader > "$RUN/gpu.txt" 2>&1

# MoE models run FlashInfer's CUTLASS fused-MoE kernels, which are JIT-built for sm_121 on first use
# and cached in ~/.cache/flashinfer. Build them before vLLM loads any weights so nvcc gets the whole
# memory pool, and so startup_s leaves out the one-time build (a no-op once cached).
if (( MOE )); then
  T0=$(date +%s)
  ./ctr python -c 'from flashinfer.fused_moe.core import get_cutlass_fused_moe_module as g; g("121")' \
    > "$RUN/flashinfer_prebuild.log" 2>&1 || { echo "== FlashInfer MoE prebuild failed"; tail -20 "$RUN/flashinfer_prebuild.log"; exit 3; }
  echo "== FlashInfer MoE kernels ready in $(( $(date +%s) - T0 )) s"
fi

nohup ./ctr python "$QC/mem_sampler.py" --out "$RUN/mem_samples.csv" --interval 1 \
  </dev/null > "$RUN/sampler.log" 2>&1 &
SAMPLER=$!
sleep 5

T_LAUNCH=$(date +%s.%N)
./ctr vllm serve "$MODEL" "${SERVE_ARGS[@]}" </dev/null > "$RUN/vllm_server.log" 2>&1 &
SPID=$!

READY=0
while true; do
  if ! kill -0 "$SPID" 2>/dev/null; then echo "== server exited during startup"; break; fi
  if curl -sf -o /dev/null "http://127.0.0.1:$PORT/health"; then READY=1; break; fi
  if (( $(date +%s) - ${T_LAUNCH%.*} > STARTUP_TIMEOUT_S || $(date +%s) > JOB_END - 600 )); then
    echo "== startup timeout after $STARTUP_TIMEOUT_S s"; break
  fi
  sleep 1
done
T_READY=$(date +%s.%N)
echo "== $(date -Is) ready=$READY startup_s=$(awk "BEGIN{print $T_READY - $T_LAUNCH}")"

T_CLIENT_END=""
if (( READY )); then
  # Scheduler state every 2 s: running / waiting requests and KV-cache usage.
  ( while kill -0 "$SPID" 2>/dev/null; do
      ts=$(date +%s.%N)
      curl -s -m 2 "http://127.0.0.1:$PORT/metrics" \
        | grep -E '^vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc|gpu_cache_usage_perc|num_preemptions_total)[{ ]' \
        | sed "s/^/$ts /"
      sleep 2
    done ) > "$RUN/metrics_poll.log" 2>/dev/null &
  POLLER=$!
  COMMON=(--base-url "http://127.0.0.1:$PORT/v1" --model "$KEY" --engine "$KEY")
  ./ctr python "$LG/loadgen.py" "${COMMON[@]}" --mode both "${MATRIX[@]}" \
      --thinking off --ignore-eos --max-tokens 128 \
      --deadline-epoch $(( JOB_END - 1200 )) --out "$OUT/results_${KEY}.csv" 2>&1 | tee "$RUN/loadgen.log"
  ./ctr python "$LG/loadgen.py" "${COMMON[@]}" --mode closed --workloads ctx2k "${THINK[@]}" \
      --thinking on --warmup 0 \
      --deadline-epoch $(( JOB_END - 900 )) --out "$OUT/thinking_${KEY}.csv" 2>&1 | tee "$RUN/thinking.log"
  T_CLIENT_END=$(date +%s.%N)
  curl -s "http://127.0.0.1:$PORT/metrics" > "$RUN/metrics_end.txt"
fi

cat > "$RUN/run_meta.env" <<EOF
key=$KEY
model=$MODEL_ID
model_path=$MODEL
profile=$PROFILE
job_id=$SLURM_JOB_ID
node=$(hostname)
t_launch=$T_LAUNCH
t_ready=$T_READY
ready=$READY
t_client_end=$T_CLIENT_END
extra_serve_args=${EXTRA_SERVE_ARGS:-}
EOF

cleanup
SPID=""; SAMPLER=""; POLLER=""
./ctr python "$LG/collect_meta.py" --run "$RUN" --out "$OUT/meta_${KEY}.json"
echo "== $(date -Is) done"
