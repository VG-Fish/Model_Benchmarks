#!/bin/bash
#SBATCH -A mithuna
#SBATCH -p gb10
#SBATCH --gres=gpu:1
#SBATCH -c 20
#SBATCH -t 01:30:00
#SBATCH -J qc-bench
#SBATCH -o /home/gopal21/AI_ECE_Tutor/Model_Benchmarks/quant_qlora/quant_compare/logs/%x-%j.out
#
# Serve one model variant with vLLM on a GB10 node and benchmark it with client.py.
#   sbatch -J qc-quant    serve_bench.sbatch quant
#   sbatch -J qc-baseline -t 02:00:00 serve_bench.sbatch baseline
#   sbatch -J qc-smoke    -t 00:40:00 serve_bench.sbatch smoke --limit 6 --conc-levels 4
# Extra args after the variant go to client.py. EXTRA_SERVE_ARGS (env) is appended to the
# vllm serve flags for debugging only (e.g. --enforce-eager); the comparison runs leave it empty.
set -uo pipefail

VARIANT=${1:?usage: serve_bench.sbatch <baseline|quant|smoke> [client args]}
shift
CLIENT_ARGS=("$@")
ROOT=/home/gopal21/AI_ECE_Tutor/Model_Benchmarks
QC=$ROOT/quant_qlora/quant_compare
cd "$ROOT" || exit 1

case "$VARIANT" in
  baseline) MODEL=google/gemma-4-31B-it ;;
  quant)    MODEL=google/gemma-4-31B-it-qat-w4a16-ct ;;
  smoke)    MODEL=google/gemma-4-E2B-it ;;
  *) echo "unknown variant $VARIANT"; exit 2 ;;
esac

MODEL_ID=$MODEL                       # HF repo id (labels, disk size)
MODEL=${MODEL_PATH_OVERRIDE:-$MODEL}  # what vllm serve loads (e.g. a resharded local copy)
RUN=$QC/runs/${VARIANT}-${SLURM_JOB_ID}
mkdir -p "$RUN" "$QC/results"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
# GB10 workaround (driver 595.58.03): a single default-allocator CUDA block >= 4 GiB gives
# 'illegal memory access' / 'unspecified launch failure'; the VMM-backed expandable segments
# allocator avoids it (KV-cache tensors and E2B's 4.7 GB embedding exceed 4 GiB).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
STARTUP_TIMEOUT_S=${STARTUP_TIMEOUT_S:-1500}   # fail fast if loading hangs
# Fresh, job-private compile cache => every run is a cold start (no torch.compile cache hit).
export VLLM_CACHE_ROOT=/tmp/gopal21-vllm-cache-$SLURM_JOB_ID
PORT=$(( 20000 + SLURM_JOB_ID % 20000 ))
JOB_END=$(date -d "$(scontrol show job "$SLURM_JOB_ID" | grep -o 'EndTime=[^ ]*' | cut -d= -f2)" +%s)

# Identical for every variant; only the model path differs.
SERVE_ARGS=(
  --served-model-name co_ta
  --host 127.0.0.1 --port "$PORT"
  --max-model-len 8192
  --language-model-only
  --kv-cache-memory-bytes 16G
  --gpu-memory-utilization 0.80   # only the startup free-memory check; KV size is fixed above
  --safetensors-load-strategy eager   # GB10 workaround: GPU copies straight from an NFS mmap hang
  --no-enable-prefix-caching
  --default-chat-template-kwargs '{"enable_thinking": false}'
  --seed 0
)
# shellcheck disable=SC2206
[[ -n "${EXTRA_SERVE_ARGS:-}" ]] && SERVE_ARGS+=(${EXTRA_SERVE_ARGS})

SPID=""; SAMPLER=""
cleanup() {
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

echo "== $(date -Is) job=$SLURM_JOB_ID node=$(hostname) variant=$VARIANT model=$MODEL_ID path=$MODEL port=$PORT"
echo "== job end $(date -d @"$JOB_END" -Is)"
{ printf 'HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=%s ' "$PYTORCH_CUDA_ALLOC_CONF"
  printf '%q ' ./ctr vllm serve "$MODEL" "${SERVE_ARGS[@]}"; echo; } > "$RUN/serve_cmd.txt"
cat "$RUN/serve_cmd.txt"

./ctr python "$QC/cuda_meminfo.py" before > "$RUN/meminfo_before.json" 2> "$RUN/meminfo_before.err"
cat "$RUN/meminfo_before.json"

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
  curl -s "http://127.0.0.1:$PORT/v1/models" > "$RUN/models.json"
  curl -s "http://127.0.0.1:$PORT/metrics" > "$RUN/metrics_ready.txt"
  ./ctr python "$QC/cuda_meminfo.py" ready > "$RUN/meminfo_ready.json" 2> "$RUN/meminfo_ready.err"
  cat "$RUN/meminfo_ready.json"
  ./ctr python "$QC/client.py" --base-url "http://127.0.0.1:$PORT/v1" --model co_ta \
      --eval "$QC/eval_set.jsonl" --out "$RUN/client_raw.json" --max-tokens 512 \
      --deadline-epoch $(( JOB_END - 420 )) "${CLIENT_ARGS[@]}" 2>&1 | tee "$RUN/client.log"
  T_CLIENT_END=$(date +%s.%N)
  curl -s "http://127.0.0.1:$PORT/metrics" > "$RUN/metrics_end.txt"
  ./ctr python "$QC/cuda_meminfo.py" after > "$RUN/meminfo_after.json" 2> "$RUN/meminfo_after.err"
fi

cat > "$RUN/run_meta.env" <<EOF
variant=$VARIANT
model=$MODEL_ID
model_path=$MODEL
job_id=$SLURM_JOB_ID
node=$(hostname)
port=$PORT
t_launch=$T_LAUNCH
t_ready=$T_READY
ready=$READY
t_client_end=$T_CLIENT_END
vllm_cache_root=$VLLM_CACHE_ROOT
extra_serve_args=${EXTRA_SERVE_ARGS:-}
EOF

cleanup
SPID=""; SAMPLER=""
./ctr python "$QC/collect_run.py" --run "$RUN" --out "$QC/results/$VARIANT.json"
echo "== $(date -Is) done"
