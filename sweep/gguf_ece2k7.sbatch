#!/bin/bash
#SBATCH -A mithuna
#SBATCH -p gb10
#SBATCH --gres=gpu:1
#SBATCH -c 20
#SBATCH -t 02:00:00
#SBATCH -J ev-gemma-gguf
#SBATCH -o /home/gopal21/AI_ECE_Tutor/Model_Benchmarks/sweep/logs/%x-%j.out
# Build only an isolated official llama.cpp runtime, then evaluate already-cached GGUF weights.
set -euo pipefail
cd "${SWEEP_ROOT:?isolated SWEEP_ROOT required}"
source sweep/serve_lib.sh
sweep_env
RESULTS_ROOT=${RESULTS_ROOT:?absolute results root required}
LLAMA_CPP_SOURCE=${LLAMA_CPP_SOURCE:-/scratch/rowdy/gopal21/gb10_sweep/evals/ece2k7-20261018/llama.cpp}
LLAMA_ENV=${LLAMA_ENV:-/scratch/rowdy/gopal21/gb10_sweep/envs/llamacpp-ece2k7}
MODEL_PATH=${MODEL_PATH:-/home/gopal21/.cache/huggingface/hub/models--unsloth--gemma-4-31B-it-qat-GGUF/snapshots/43cc1aeb31adf47ec06a854507ce552cd9862e6f/gemma-4-31B-it-qat-UD-Q4_K_XL.gguf}
CHAT_TEMPLATE=${CHAT_TEMPLATE:-/home/gopal21/.cache/huggingface/hub/models--google--gemma-4-31B-it-qat-w4a16-ct/snapshots/52f3f65bc7a02d555763bc923bd1d9094898219d/chat_template.jinja}
NAME=gemma4-31b-gguf-ud-q4-k-xl-base
BUILD_DIR=$LLAMA_CPP_SOURCE/build-ece2k7-sm121
BINARY=$BUILD_DIR/bin/llama-server
SERVER_DIR=$RESULTS_ROOT/servers/$NAME.llamacpp-$SLURM_JOB_ID
mkdir -p "$SERVER_DIR"
PORT=$(( 20000 + SLURM_JOB_ID % 20000 ))
BASE_URL=http://127.0.0.1:$PORT/v1
SPID=""; SAMPLER=""; STAGE=preflight
export CMAKE_BUILD_PARALLEL_LEVEL=6 MAX_JOBS=6
# GB10's shared memory/driver requires resident CPU sources and avoids large cudaMalloc blocks.
# Native llama.cpp reads this switch in ggml_cuda_device_malloc and uses cudaMallocManaged.
export GGML_CUDA_ENABLE_UNIFIED_MEMORY=1

write_status() {
  python3 - "$SERVER_DIR/status.json" "$STAGE" "${1:-0}" "$SLURM_JOB_ID" <<'PY'
from datetime import datetime, timezone
import json, pathlib, sys
path, stage, rc, job = sys.argv[1:]
p = pathlib.Path(path)
temporary = p.with_suffix('.json.tmp')
temporary.write_text(json.dumps({'stage': stage, 'returncode': int(rc), 'job_id': job,
                                'updated_utc': datetime.now(timezone.utc).isoformat()}, indent=2))
temporary.replace(p)
PY
}

cleanup() {
  local rc=$?
  trap - EXIT
  if [[ -n "$SPID" ]]; then
    kill -TERM -- "-$SPID" 2>/dev/null || true
    for _ in $(seq 1 30); do kill -0 "$SPID" 2>/dev/null || break; sleep 1; done
    kill -KILL -- "-$SPID" 2>/dev/null || true
  fi
  [[ -z "$SAMPLER" ]] || kill "$SAMPLER" 2>/dev/null || true
  write_status "$rc"
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 143' TERM INT
write_status
test -f "$MODEL_PATH"
test -f "$CHAT_TEMPLATE"
test -f "$LLAMA_CPP_SOURCE/src/models/gemma4.cpp"
test -x "$LLAMA_ENV/bin/cmake"
SOURCE_COMMIT=$(git -C "$LLAMA_CPP_SOURCE" rev-parse HEAD)
test "$SOURCE_COMMIT" = ff5a23376725e5a889fa0bfb987b7541dc304da0

STAGE=configure; write_status
./ctr "$LLAMA_ENV/bin/cmake" -S "$LLAMA_CPP_SOURCE" -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 \
  -DGGML_NATIVE=OFF -DGGML_CPU_KLEIDIAI=OFF -DGGML_CUDA_FA_QUANTS=f16-f16 \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_CURL=OFF > "$SERVER_DIR/configure.log" 2>&1
STAGE=build; write_status
timeout 6000 ./ctr "$LLAMA_ENV/bin/cmake" --build "$BUILD_DIR" --target llama-server \
  --config Release --parallel 6 > "$SERVER_DIR/build.log" 2>&1
./ctr "$BINARY" --version > "$SERVER_DIR/runtime-version.txt" 2>&1
python3 - "$SERVER_DIR/runtime.json" "$SOURCE_COMMIT" "$BINARY" "$SERVER_DIR/runtime-version.txt" <<'PY'
import json, pathlib, sys
out, commit, binary, version = sys.argv[1:]
pathlib.Path(out).write_text(json.dumps({'engine': 'llama.cpp', 'source_commit': commit,
    'binary': binary, 'cuda_arch': 121, 'build_parallelism': 6,
    'allocation': 'cudaMallocManaged', 'mmap_enabled': False,
    'version_output': pathlib.Path(version).read_text(),
    'source_url': 'https://github.com/ggml-org/llama.cpp'}, indent=2))
PY

STAGE=startup; write_status
ARGS=(--model "$MODEL_PATH" --alias "$NAME" --host 127.0.0.1 --port "$PORT"
  --load-mode none --lazy-mode off --n-gpu-layers 999 --ctx-size 131072 --parallel 8 --cont-batching
  --batch-size 2048 --ubatch-size 512 --cache-type-k f16 --cache-type-v f16
  --flash-attn on --no-cache-prompt --cache-reuse 0 --seed 0 --temp 0
  --repeat-penalty 1 --presence-penalty 0 --frequency-penalty 0 --top-k 0 --top-p 1 --min-p 0
  --jinja --chat-template-file "$CHAT_TEMPLATE" --chat-template-kwargs '{"enable_thinking":false}'
  --reasoning off --reasoning-budget 0 --metrics --threads 20 --threads-batch 20)
printf '%s\n' "${ARGS[@]}" > "$SERVER_DIR/serve_args.txt"
T_LAUNCH=$(date +%s.%N)
nohup ./ctr python quant_qlora/quant_compare/mem_sampler.py --out "$SERVER_DIR/mem_samples.csv" \
  --interval 1 < /dev/null > "$SERVER_DIR/sampler.log" 2>&1 &
SAMPLER=$!
setsid ./ctr "$BINARY" "${ARGS[@]}" < /dev/null > "$SERVER_DIR/llama_server.log" 2>&1 &
SPID=$!
READY=0
for _ in $(seq 1 900); do
  kill -0 "$SPID" 2>/dev/null || break
  if curl -fsS -o /dev/null "http://127.0.0.1:$PORT/health"; then READY=1; break; fi
  (( $(date +%s) < SWEEP_JOB_END - 600 )) || break
  sleep 2
done
(( READY == 1 )) || { tail -40 "$SERVER_DIR/llama_server.log"; exit 3; }
T_READY=$(date +%s.%N)
python3 - "$SERVER_DIR/server.json" "$T_LAUNCH" "$T_READY" "$SLURM_JOB_ID" "$MODEL_PATH" <<'PY'
import json, pathlib, socket, sys
out, launch, ready, job, model = sys.argv[1:]
pathlib.Path(out).write_text(json.dumps({'t_launch': float(launch), 't_ready': float(ready),
    'job_id': job, 'node': socket.gethostname(), 'ready': True, 'runtime': 'llama.cpp',
    'model_path': model, 'capacity_comparable': False, 'memory_comparable': False}, indent=2))
PY
STAGE=eval; write_status
./ctr python -m sweep.gguf_ece2k7 --runtime-info "$SERVER_DIR/runtime.json" \
  --model "$MODEL_PATH" --served-name "$NAME" --model-label gemma431b \
  --fmt gguf_ud_q4_k_xl --parser gemma4 --base-url "$BASE_URL" --server-dir "$SERVER_DIR" \
  --eval-file "${EVAL_FILE:-evals/ece2k7.jsonl}" --results-root "$RESULTS_ROOT" \
  --concurrency 8 --answer-max 2048 --deadline-epoch "$(( SWEEP_JOB_END - 300 ))"
STAGE=complete
