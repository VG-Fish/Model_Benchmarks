# Sourced by check_ckpt.sh and pipeline.sbatch (inside a Slurm allocation on a GB10 node, cwd = repo root).
# vLLM flags and GB10 workarounds follow loadgen/serve_loadgen.sbatch and quant_compare/deployment_note.md §3.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True        # workaround A
export VLLM_CACHE_ROOT=/tmp/gopal21-vllm-cache-${SLURM_JOB_ID:-$$}
export MAX_JOBS=${MAX_JOBS:-6}
PORT=${PORT:-$(( 20000 + ${SLURM_JOB_ID:-$$} % 20000 ))}
BASE_URL=http://127.0.0.1:$PORT/v1
SPID=""; SAMPLER=""; STARTUP_S=""

mem_sampler_start() {  # <csv>
  nohup ./ctr python quant_qlora/quant_compare/mem_sampler.py --out "$1" --interval 1 </dev/null >/dev/null 2>&1 &
  SAMPLER=$!
}

mem_peak() {  # <csv> <from epoch> <to epoch> -> peak sys_used_gib (node, GiB) in that window
  awk -F, -v a="$2" -v b="$3" 'NR>1 && $1>=a && $1<=b && $4>m {m=$4} END{printf "%.1f", m}' "$1"
}

# vllm_start <model dir|id> <served name> <log> [extra vllm args...]
vllm_start() {
  local model=$1 name=$2 log=$3; shift 3
  # GB10 counts page cache as used: drop the cache of the files we just read/wrote, and size the
  # startup check from what is really free (KV size is pinned below, so util is only a sanity bound).
  local util i
  for i in 1 2 3 4 5 6; do   # memory of a just-stopped engine can take a while to come back
    util=$(./ctr python quant_qlora/nvfp4/dropcache.py "$model" ${DROP_EXTRA:-} 2>>"${log%.log}.dropcache") || util=0.85
    [[ $util =~ ^0\.[0-9]+$ ]] || util=0.85
    awk "BEGIN{exit !($util >= 0.76)}" && break
    sleep 15
  done
  _vllm_launch "$model" "$name" "$log" "$util" "$@" && return 0
  # free memory can still drift below util x total before vLLM checks it: retry once, lower
  grep -q "less than desired GPU memory utilization" "$log" || return 1
  util=$(awk "BEGIN{u=$util-0.04; printf \"%.2f\", (u<0.3?0.3:u)}")
  echo "== retry with gpu-memory-utilization $util"
  _vllm_launch "$model" "$name" "$log" "$util" "$@"
}

_vllm_launch() {  # <model> <name> <log> <util> [extra vllm args...]
  local model=$1 name=$2 log=$3 util=$4; shift 4
  echo "== gpu-memory-utilization $util ($(tail -1 "${log%.log}.dropcache" 2>/dev/null))"
  local args=(
    --served-model-name "$name" --host 127.0.0.1 --port "$PORT"
    --max-model-len "${MAX_MODEL_LEN:-16384}"
    --language-model-only
    --kv-cache-memory-bytes "${KV_BYTES:-24G}"
    --gpu-memory-utilization "$util"        # workaround D (<= 0.85)
    --safetensors-load-strategy eager      # workaround B
    --no-enable-prefix-caching
    --reasoning-parser qwen3
    --seed 0
    "$@"
  )
  { printf 'PYTORCH_CUDA_ALLOC_CONF=%s ' "$PYTORCH_CUDA_ALLOC_CONF"; printf '%q ' ./ctr vllm serve "$model" "${args[@]}"; echo; } > "${log%.log}.cmd"
  ./ctr vllm serve "$model" "${args[@]}" </dev/null > "$log" 2>&1 &
  SPID=$!
  local t0; t0=$(date +%s)
  while true; do
    if ! kill -0 "$SPID" 2>/dev/null; then echo "== server exited during startup"; tail -n 40 "$log"; SPID=""; return 1; fi
    if curl -sf -o /dev/null "http://127.0.0.1:$PORT/health"; then break; fi
    if (( $(date +%s) - t0 > ${STARTUP_TIMEOUT_S:-1800} )); then echo "== startup timeout"; tail -n 20 "$log"; return 1; fi
    sleep 2
  done
  STARTUP_S=$(( $(date +%s) - t0 ))
  echo "== $(date -Is) vLLM ready: $name ($model) in ${STARTUP_S}s"
}

vllm_stop() {
  if [[ -n "$SPID" ]]; then
    kill -INT "$SPID" 2>/dev/null
    for _ in $(seq 1 60); do kill -0 "$SPID" 2>/dev/null || break; sleep 1; done
    kill -9 "$SPID" 2>/dev/null
  fi
  pkill -u "$USER" -f "vllm serve .*--port $PORT" 2>/dev/null
  SPID=""
  gpu_wait_free
}

gpu_wait_free() {  # wait (<= 2 min) until no process holds the GPU, so the next stage gets the pool
  local i
  for i in $(seq 1 24); do
    [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]] && break
    sleep 5
  done
  sleep 5
}

serve_cleanup() {
  vllm_stop
  [[ -n "$SAMPLER" ]] && kill "$SAMPLER" 2>/dev/null
  rm -rf "$VLLM_CACHE_ROOT"
}
