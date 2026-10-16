#!/bin/bash
#SBATCH -A mithuna
#SBATCH -p gb10
#SBATCH --gres=gpu:1
#SBATCH -c 20
#SBATCH -t 01:15:00
#SBATCH -J p0-nemo
#SBATCH -o /home/gopal21/AI_ECE_Tutor/Model_Benchmarks/phase0/nemotron/logs/%x-%j.out
#
# Serve nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB with the vLLM nightly image (./ctr-nightly) on one
# GB10 node and measure it on evals/placeholder.jsonl with phase0/nemotron/nemo_eval.py (client in ./ctr).
#   sbatch phase0/nemotron/nemo_serve.sbatch base               # dfl0: probe + all levels + conc 1 + tools
#   sbatch -t 01:30:00 phase0/nemotron/nemo_serve.sbatch specs 7 3 5   # one launch per DFlash depth
#   sbatch -t 00:30:00 phase0/nemotron/nemo_serve.sbatch probe 0 7     # probe only
# Serve flags = the model card's recipe adapted to the sweep: text only, 16k context, 16 sequences,
# prefix caching off, fixed 32 GiB KV, GB10 workarounds from loadgen/serve_loadgen.sbatch. The card's
# --mamba-cache-mode align is left out (deprecated no-op in this build; follows prefix caching).
set -uo pipefail
PLAN=${1:-probe}; shift || true
ROOT=/home/gopal21/AI_ECE_Tutor/Model_Benchmarks
cd "$ROOT" || exit 1
source sweep/serve_lib.sh
sweep_env                                   # HF offline, expandable segments, per-job VLLM_CACHE_ROOT, MAX_JOBS
export VLLM_USE_V2_MODEL_RUNNER=1           # model card

CKPT=nemo74b-iq2-base
MODEL_ID=nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB
DRAFT_ID=nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr
SNAP=$(ls -d ~/.cache/huggingface/hub/models--nvidia--NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB/snapshots/* | head -1)
PORT=$(( 20000 + SLURM_JOB_ID % 20000 ))
BASE_URL=http://127.0.0.1:$PORT/v1
JOB_END=$SWEEP_JOB_END
STARTUP_TIMEOUT_S=${STARTUP_TIMEOUT_S:-2400}
MEM_BAD=0; SPID=""; SAMPLER=""; D=""

descendants() { local c; for c in $(pgrep -P "$1" 2>/dev/null); do echo "$c"; descendants "$c"; done; }

stop_server() {
  # phase0 jobs 825/826: killing only the wrapper left EngineCore holding the weights; kill the tree,
  # then wait for the memory to come back before another launch.
  [[ -n "$D" && -n "$SPID" ]] && curl -s -m 5 "http://127.0.0.1:$PORT/metrics" > "$D/metrics_end.txt" 2>/dev/null
  local pids=""
  [[ -n "$SPID" ]] && pids="$SPID $(descendants "$SPID")"
  [[ -n "$pids" ]] && kill -INT $pids 2>/dev/null
  for _ in $(seq 1 60); do
    local alive=0; for p in $pids; do kill -0 "$p" 2>/dev/null && alive=1; done
    (( alive )) || break; sleep 1
  done
  [[ -n "$pids" ]] && kill -9 $pids 2>/dev/null
  pkill -u "$USER" -f "vllm serve .*--port $PORT" 2>/dev/null
  pkill -u "$USER" -f "VLLM::EngineCore" 2>/dev/null   # gres gpu:1: this node's GPU is ours alone
  [[ -n "$SAMPLER" ]] && kill "$SAMPLER" 2>/dev/null; SAMPLER=""
  [[ -n "$D" ]] && pkill -u "$USER" -f "mem_sampler.py --out $D" 2>/dev/null
  SPID=""
  for _ in $(seq 1 90); do
    local avail; avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]] && (( avail >= 108 )) && break
    sleep 2
  done
  local avail; avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  echo "== $(date -Is) server stopped; MemAvailable $avail GiB"
  if (( avail < 100 )); then
    pkill -9 -u "$USER" -f "vllm" 2>/dev/null; sleep 30
    avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    echo "== after pkill -9 vllm: MemAvailable $avail GiB"
    (( avail < 100 )) && MEM_BAD=1
  fi
}
cleanup() { stop_server; rm -rf "$VLLM_CACHE_ROOT"; }
trap cleanup EXIT
trap 'exit 143' TERM INT

# launch K  (K = DFlash speculative tokens; 0 = no drafter) -> D, SPID; returns 0 when /health answers
launch() {
  local k=$1 spec=dfl$1
  D=$ROOT/results/servers/$CKPT.$spec-$SLURM_JOB_ID; mkdir -p "$D"
  if (( MEM_BAD )); then echo "== $spec: skipped, memory not released by the previous launch"; return 1; fi
  if (( $(date +%s) > JOB_END - 900 )); then echo "== $spec: skipped, under 15 min left"; return 1; fi
  local args=("$MODEL_ID" --served-model-name "$CKPT" --host 127.0.0.1 --port "$PORT"
    --trust-remote-code --load-format auto --tensor-parallel-size 1
    --max-model-len 16384 --max-num-seqs "${MAX_SEQS:-16}" --enable-chunked-prefill
    --kv-cache-dtype fp8 --kv-cache-memory-bytes "${KV_BYTES:-32G}" --gpu-memory-utilization 0.85
    --safetensors-load-strategy eager --no-enable-prefix-caching --language-model-only
    --linear-backend b12x --moe-backend b12x --attention-backend FLASHINFER
    --mamba-backend flashinfer --mamba-ssm-cache-dtype bfloat16 --mamba-cache-dtype bfloat16
    --enable-auto-tool-choice --tool-call-parser qwen3_coder
    --reasoning-parser-plugin "$SNAP/ultra_v3_reasoning_parser.py" --reasoning-parser ultra_v3
    --seed 0)
  (( k > 0 )) && args+=(--speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFT_ID\",\"num_speculative_tokens\":$k,\"rejection_sample_method\":\"standard\",\"attention_backend\":\"FLASHINFER\",\"draft_load_config\":{\"load_format\":\"auto\"}}")
  # shellcheck disable=SC2206
  [[ -n "${EXTRA_SERVE_ARGS:-}" ]] && args+=(${EXTRA_SERVE_ARGS})
  printf '%s\n' "${args[@]}" > "$D/serve_args.txt"
  { printf 'VLLM_USE_V2_MODEL_RUNNER=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=%s ' "$PYTORCH_CUDA_ALLOC_CONF"
    printf '%q ' ./ctr-nightly vllm serve "${args[@]}"; echo; } > "$D/serve_cmd.txt"
  echo "== $(date -Is) launch $spec on $(hostname): $(cat "$D/serve_cmd.txt")"
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader > "$D/gpu.txt" 2>&1
  nohup ./ctr python quant_qlora/quant_compare/mem_sampler.py --out "$D/mem_samples.csv" --interval 1 \
    </dev/null > "$D/sampler.log" 2>&1 &
  SAMPLER=$!
  sleep 5
  local t_launch; t_launch=$(date +%s.%N)
  ./ctr-nightly vllm serve "${args[@]}" </dev/null > "$D/vllm_server.log" 2>&1 &
  SPID=$!
  local ready=0
  while true; do
    if ! kill -0 "$SPID" 2>/dev/null; then echo "== $spec: server exited during startup"; break; fi
    curl -sf -o /dev/null "http://127.0.0.1:$PORT/health" && { ready=1; break; }
    if (( $(date +%s) - ${t_launch%.*} > STARTUP_TIMEOUT_S || $(date +%s) > JOB_END - 300 )); then
      echo "== $spec: startup timeout"; break; fi
    sleep 2
  done
  local t_ready; t_ready=$(date +%s.%N)
  echo "== $(date -Is) $spec ready=$ready startup_s=$(awk "BEGIN{print $t_ready - $t_launch}")"
  cat > "$D/server.json" <<EOF
{"ckpt_key": "$CKPT", "spec": "$spec", "dflash_k": $k, "model_path": "$MODEL_ID", "port": $PORT,
 "base_url": "$BASE_URL", "job_id": "$SLURM_JOB_ID", "node": "$(hostname)", "t_launch": $t_launch,
 "t_ready": $t_ready, "ready": $ready, "job_end": $JOB_END, "server_dir": "$D", "runtime": "ctr-nightly"}
EOF
  grep -E "b12x|B12X|[Bb]ackend|[Kk]ernel|IQ2|iq2|Q8_0|NVFP4|[Ss]peculat|[Dd][Ff]lash|[Dd]raft|[Rr]easoning|Model loading took|weights took|KV cache|[Mm]amba|CUDA graph|compil|V2 model runner|[Ww]arn|ERROR|Error" \
    "$D/vllm_server.log" | cut -c1-400 | awk '!seen[$0]++' | head -200 > "$D/key_log_lines.txt"
  if (( ! ready )); then tail -n 40 "$D/vllm_server.log"; stop_server; return 1; fi
  curl -s "http://127.0.0.1:$PORT/metrics" > "$D/metrics_start.txt"
  return 0
}

EV() { ./ctr python -m phase0.nemotron.nemo_eval --base-url "$BASE_URL" --server-dir "$D" \
         --deadline-epoch $(( JOB_END - 420 )) "$@"; }
probe() { ./ctr python -m phase0.nemotron.probe --base-url "$BASE_URL" --out "$D/probe.json" 2>&1 | tail -n 30; }
latest() { ls -d "$ROOT/results/runs/$1"/"$2"-* 2>/dev/null | tail -1; }
think_pct() {  # think_pct RUN_DIR Q -> integer percentile of reasoning_tokens
  ./ctr python -c "
import json,sys; from sweep.summarize_run import pct
r=[json.loads(l) for l in open(sys.argv[1]+'/records.jsonl') if l.strip()]
t=[x['reasoning_tokens'] for x in r if not x['error'] and x['reasoning_tokens'] is not None]
print(int(round(pct(t, float(sys.argv[2])))) if t else 0)" "$1" "$2"
}

echo "== $(date -Is) job=$SLURM_JOB_ID node=$(hostname) plan=$PLAN args=$* end=$(date -d @"$JOB_END" -Is)"
case "$PLAN" in
  probe)
    for k in "${@:-0}"; do launch "$k" && probe; stop_server; done ;;
  base)
    if launch 0; then
      probe
      EV --spec dfl0 --kind eval --conc 8 --levels off,high,medium
      HI=$(latest "$CKPT.high.dfl0" eval)
      if [[ -n "$HI" ]]; then
        P25=$(think_pct "$HI" 25); MED=$(think_pct "$HI" 50)
        echo "== high thinking p25=$P25 median=$MED ($HI)"
        echo "{\"nemo74b\": {\"p25\": $P25, \"median\": $MED, \"source_run\": \"${HI#$ROOT/}\"}}" > "$D/budgets_nemo74b.json"
        (( P25 > 0 )) && EV --spec dfl0 --kind eval --conc 8 --levels low --low-budget "$P25"
      fi
      EV --spec dfl0 --kind smoke --conc 1 --levels off --limit 24
      EV --spec dfl0 --kind smoke --conc 1 --levels high --limit 8
      for th in off on; do
        ./ctr python -m sweep.tools.e2e_run run --base-url "$BASE_URL" --model "$CKPT" --mode tools \
          --thinking "$th" --conc 1 --max-tokens 6144 --deadline-epoch $(( JOB_END - 360 )) \
          --out "$D/tools_$th.jsonl" 2>&1 | tail -n 12
      done
      ./ctr python -m sweep.tools.e2e_run report "$D"/tools_*.jsonl 2>&1 | tail -n 8
    fi
    stop_server ;;
  specs)
    REF_OFF=$(latest "$CKPT.off.dfl0" eval); REF_HI=$(latest "$CKPT.high.dfl0" eval)
    for k in "${@:-7}"; do
      if launch "$k"; then
        probe
        EV --spec "dfl$k" --kind mtpcheck --conc 8 --levels off,high --limit 24
        for lv in off high; do
          ref=$REF_OFF; [[ $lv == high ]] && ref=$REF_HI
          run=$(latest "$CKPT.$lv.dfl$k" mtpcheck)
          [[ -n "$run" && -n "$ref" ]] && ./ctr python -m sweep.mtp_check "$run" --ref "$ref" 2>&1 | tail -n 3
        done
        EV --spec "dfl$k" --kind smoke --conc 1 --levels off --limit 24
        [[ "$k" == "${SPEC_EXTRA_K:-7}" ]] && EV --spec "dfl$k" --kind smoke --conc 1 --levels high --limit 8
      fi
      stop_server
    done ;;
  *) echo "unknown plan $PLAN"; exit 2 ;;
esac
echo "== $(date -Is) done"
