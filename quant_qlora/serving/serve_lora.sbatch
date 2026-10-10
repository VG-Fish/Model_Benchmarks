#!/bin/bash
#SBATCH -A mithuna
#SBATCH -p gb10
#SBATCH --gres=gpu:1
#SBATCH -c 20
#SBATCH -t 01:30:00
#SBATCH -J t4-serve
#SBATCH -o /home/gopal21/AI_ECE_Tutor/Model_Benchmarks/quant_qlora/serving/logs/%x-%j.out
#
# Serve a base model + the co_TA LoRA adapter(s) with vLLM 0.30 on one GB10 node and evaluate with
# eval_client.py. Several configs run one after another in the same allocation:
#   sbatch -J t4-e2b   -t 01:00:00 serve_lora.sbatch e2b e2b_merged
#   sbatch -J t4-w4a16 -t 01:30:00 serve_lora.sbatch w4a16
#   sbatch -J t4-bf16  -t 02:00:00 serve_lora.sbatch bf16
# Serve flags are the quant_compare/serve_bench.sbatch recipe (GB10 workarounds) + the LoRA flags.
set -uo pipefail

ROOT=/home/gopal21/AI_ECE_Tutor/Model_Benchmarks
SV=$ROOT/quant_qlora/serving
AD=$ROOT/quant_qlora/qlora/outputs
KVAD=$HOME/.cache/task4_adapters/31b_vllm        # make_vllm_adapter.py output (31B only)
cd "$ROOT" || exit 1
mkdir -p "$SV/results" "$SV/logs"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # GB10: >=4 GiB cudaMalloc blocks fault
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True              # only to time /v1/load_lora_adapter
STARTUP_TIMEOUT_S=${STARTUP_TIMEOUT_S:-1800}
# vLLM auto-detects Gemma 4's template as 'openai' content format, so the system prompt arrives as a
# list of text parts, which the template renders as `text + ' '`: one extra token vs. the training /
# HF eval prompt. 'string' makes the served prompt token-identical. CONTENT_FMT=auto reproduces it.
CONTENT_FMT=${CONTENT_FMT:-string}
TAG_SUFFIX=""; [[ $CONTENT_FMT != string ]] && TAG_SUFFIX="_fmt-$CONTENT_FMT"
JOB_END=$(date -d "$(scontrol show job "$SLURM_JOB_ID" | grep -o 'EndTime=[^ ]*' | cut -d= -f2)" +%s)
echo "== $(date -Is) job=$SLURM_JOB_ID node=$(hostname) configs=$* end=$(date -d @"$JOB_END" -Is)"

SPID=""; VCACHE=""; PORT=""
cleanup() {
  [[ -n "$SPID" ]] && kill -INT "$SPID" 2>/dev/null
  for _ in $(seq 1 60); do [[ -n "$SPID" ]] && kill -0 "$SPID" 2>/dev/null || break; sleep 1; done
  [[ -n "$SPID" ]] && kill -9 "$SPID" 2>/dev/null
  [[ -n "$PORT" ]] && pkill -u "$USER" -f "vllm serve .*--port $PORT" 2>/dev/null
  [[ -n "$VCACHE" ]] && rm -rf "$VCACHE"
  SPID=""
}
trap cleanup EXIT
trap 'exit 143' TERM INT

IDX=0
for CONFIG in "$@"; do
  IDX=$((IDX + 1))
  LORA_ARGS=(--enable-lora --max-lora-rank 16 --max-loras 1 --max-cpu-loras 4)
  CLIENT=(--seq-n 32 --fixed-tokens 256 --fixed-reps 3)
  BASE_REF=base; RUNTIME=""
  case "$CONFIG" in
    e2b)
      MODEL=google/gemma-4-E2B-it; HFTOK=$MODEL; REF=e2b
      LORA_ARGS+=(--lora-modules "tutor=$AD/e2b/adapter"); MODELS=tutor,co_ta
      RUNTIME="tutor_rt=$AD/e2b/adapter" ;;
    e2b_merged)
      MODEL=$HOME/.cache/task4_merged/e2b; HFTOK=google/gemma-4-E2B-it; REF=e2b
      LORA_ARGS=(); MODELS=co_ta; BASE_REF=adapter
      if [[ ! -f $MODEL/merge_info.json ]]; then
        echo "== $(date -Is) merging E2B adapter -> $MODEL"
        ./ctr python "$SV/merge_adapter.py" --base google/gemma-4-E2B-it --adapter "$AD/e2b/adapter" \
          --out "$MODEL" </dev/null > "$SV/logs/merge_e2b-$SLURM_JOB_ID.log" 2>&1 \
          || { echo "== merge failed"; tail -30 "$SV/logs/merge_e2b-$SLURM_JOB_ID.log"; continue; }
      fi ;;
    w4a16|bf16)
      if [[ $CONFIG == w4a16 ]]; then MODEL=google/gemma-4-31B-it-qat-w4a16-ct
      else MODEL=$HOME/.cache/task4_reshard/gemma-4-31B-it   # same weights as google/gemma-4-31B-it, 4 GB shards
           CLIENT=(--seq-n 8 --fixed-tokens 128 --fixed-reps 2); fi
      HFTOK=google/gemma-4-31B-it; REF=31b
      [[ -f $KVAD/vllm_patch.json ]] || ./ctr python "$SV/make_vllm_adapter.py" --adapter "$AD/31b/adapter" \
          --base google/gemma-4-31B-it --out "$KVAD" </dev/null
      LORA_ARGS+=(--lora-modules "tutor_kv=$KVAD" "tutor=$AD/31b/adapter"); MODELS=tutor_kv,co_ta,tutor
      RUNTIME="tutor_rt=$KVAD" ;;
    *) echo "unknown config $CONFIG"; continue ;;
  esac

  RUN=$SV/logs/run-$CONFIG$TAG_SUFFIX-$SLURM_JOB_ID
  mkdir -p "$RUN"
  PORT=$(( 20000 + (SLURM_JOB_ID % 1000) * 10 + IDX ))
  VCACHE=/tmp/gopal21-t4-vllm-cache-$SLURM_JOB_ID-$IDX   # cold compile cache, like quant_compare
  export VLLM_CACHE_ROOT=$VCACHE
  SERVE_ARGS=(
    --served-model-name co_ta
    --host 127.0.0.1 --port "$PORT"
    --max-model-len 8192
    --language-model-only
    --kv-cache-memory-bytes 16G
    --gpu-memory-utilization 0.80
    --safetensors-load-strategy eager
    --no-enable-prefix-caching
    --default-chat-template-kwargs '{"enable_thinking": false}'
    --chat-template-content-format "$CONTENT_FMT"
    --seed 0
    "${LORA_ARGS[@]}"
  )
  { printf 'HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=%s ' "$PYTORCH_CUDA_ALLOC_CONF"
    printf '%q ' ./ctr vllm serve "$MODEL" "${SERVE_ARGS[@]}"; echo; } > "$RUN/serve_cmd.txt"
  echo "== $(date -Is) [$CONFIG] $(cat "$RUN/serve_cmd.txt")"
  # page the adapter files in once (GB10: GPU copies from not-yet-resident NFS mmap pages hang)
  for a in "${LORA_ARGS[@]}"; do [[ $a == *=/* ]] && cat "${a#*=}"/*.safetensors > /dev/null; done
  MEM0=$(awk '/MemAvailable/{print $2}' /proc/meminfo)

  T0=$(date +%s.%N)
  ./ctr vllm serve "$MODEL" "${SERVE_ARGS[@]}" </dev/null > "$RUN/vllm_server.log" 2>&1 &
  SPID=$!
  READY=0
  while true; do
    if ! kill -0 "$SPID" 2>/dev/null; then echo "== server exited during startup"; break; fi
    if curl -sf -o /dev/null "http://127.0.0.1:$PORT/health"; then READY=1; break; fi
    if (( $(date +%s) - ${T0%.*} > STARTUP_TIMEOUT_S || $(date +%s) > JOB_END - 300 )); then
      echo "== startup timeout"; break; fi
    sleep 1
  done
  T1=$(date +%s.%N)
  MEM1=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  STARTUP=$(awk "BEGIN{printf \"%.1f\", $T1 - $T0}")
  echo "== $(date -Is) [$CONFIG] ready=$READY startup_s=$STARTUP"
  grep -E "Loading weights took|Model loading took|init engine|GPU KV cache size|LoRA|lora|Error|error" \
    "$RUN/vllm_server.log" | grep -v "Capturing CUDA graphs" | cut -c1-400 > "$RUN/server_key_lines.txt"
  python3 - "$RUN" "$CONFIG" "$MODEL" "$STARTUP" "$READY" "$MEM0" "$MEM1" <<'EOF'
import json, sys
run, config, model, startup, ready, m0, m1 = sys.argv[1:]
json.dump({"config": config, "model_path": model, "startup_s": float(startup), "ready": ready == "1",
           "serve_cmd": open(f"{run}/serve_cmd.txt").read().strip(),
           "memavailable_gb_before": round(int(m0) / 2**20, 1), "memavailable_gb_ready": round(int(m1) / 2**20, 1),
           "server_key_lines": open(f"{run}/server_key_lines.txt").read().splitlines()[-60:]},
          open(f"{run}/server_meta.json", "w"), indent=1)
EOF
  if (( READY )); then
    curl -s "http://127.0.0.1:$PORT/v1/models" > "$RUN/models.json"
    ./ctr python "$SV/eval_client.py" --base-url "http://127.0.0.1:$PORT" --config "$CONFIG$TAG_SUFFIX" \
      --models "$MODELS" --ref-tag "$REF" --hf-tokenizer "$HFTOK" --base-ref-mode "$BASE_REF" \
      ${RUNTIME:+--runtime-load "$RUNTIME"} --meta "$RUN/server_meta.json" \
      --out "$SV/results/$CONFIG$TAG_SUFFIX.json" --deadline-epoch $(( JOB_END - 240 )) "${CLIENT[@]}" \
      </dev/null 2>&1 | tee "$RUN/client.log"
    MEM2=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
    echo "== MemAvailable after client: $(( MEM2 / 1048576 )) GB"
  else
    tail -60 "$RUN/vllm_server.log"
  fi
  cleanup
done
echo "== $(date -Is) done"
