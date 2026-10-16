#!/bin/bash
#SBATCH -A mithuna -p gb10 --gres=gpu:1 -c 20 -t 01:15:00
#SBATCH -J ql-smoke
#SBATCH -o /home/gopal21/AI_ECE_Tutor/Model_Benchmarks/quant_qlora/qlora/logs/%x-%j.log
# End-to-end pipeline smoke on one GB10 node for a Swift-1.5 model:
#   train  : tiny QLoRA adapter (STEPS optimizer steps on data/smoke_swift.jsonl)
#   merge  : shard-wise merge into $SW/ckpts/$KEY (keeps mtp.*)
#   serve  : vLLM with MTP k=1 on the merged checkpoint (and on the base when COMPARE_BASE=1),
#            a few chat requests, spec-decode acceptance from /metrics
#   sbatch quant_qlora/qlora/jobs/smoke_swift.sbatch
#   sbatch --export=ALL,STAGES=serve,COMPARE_BASE=1 quant_qlora/qlora/jobs/smoke_swift.sbatch
# Values with commas cannot go through --export (it splits on commas); set them in the environment:
#   STAGES=train,serve SERVE_WHAT=merged,base sbatch --export=ALL quant_qlora/qlora/jobs/smoke_swift.sbatch
# Env: MODEL KEY STEPS STAGES TRAIN_ARGS COMPARE_BASE FLA ALT_STEPS SERVE_WHAT (merged,base)
set -uo pipefail
ROOT=/home/gopal21/AI_ECE_Tutor/Model_Benchmarks
Q=$ROOT/quant_qlora/qlora
SW=/scratch/rowdy/gopal21/gb10_sweep
MODEL=${MODEL:-ukisai/Swift-1.5-Ornith-9B}
KEY=${KEY:-ornith9b-bf16-qlora-smoke}
STEPS=${STEPS:-20}
STAGES=${STAGES:-train,merge,serve}
ADIR=$SW/adapters/$KEY
CK=$SW/ckpts/$KEY
RUN=$Q/logs/smoke-$SLURM_JOB_ID
mkdir -p "$RUN"
cd "$Q" || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True       # GB10 workaround A
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 MAX_JOBS=${MAX_JOBS:-6}
export VLLM_CACHE_ROOT=/tmp/gopal21-vllm-cache-$SLURM_JOB_ID
echo "== $(date -Is) job=$SLURM_JOB_ID node=$(hostname) model=$MODEL key=$KEY stages=$STAGES"
has() { [[ ",$STAGES," == *",$1,"* ]]; }

# FLA=1: put flash-linear-attention (a --no-deps install in <repo>/.venv-qlora-fla, see README) on the
# path so transformers runs Qwen3.5's Gated DeltaNet with fla's Triton kernels instead of its slow
# pure-torch reference path. FLA=0: torch path.
FLA_DIR=$ROOT/.venv-qlora-fla
train_run() {  # $1 = fla 0|1, $2 = steps, $3 = out dir, $4 = log name
  local env=()
  [[ $1 == 1 ]] && env=(env APPTAINERENV_PYTHONPATH="$FLA_DIR")
  "${env[@]}" /usr/bin/time -v ../../ctr python train_qlora.py --model "$MODEL" --train data/smoke_swift.jsonl \
      --heldout data/smoke_swift_heldout.jsonl --out "$3" --max-steps "$2" ${TRAIN_ARGS:-} > "$RUN/$4.log" 2>&1
  local rc=$?
  grep -E "^\[train\] (load stats|libs|data|LoRA|done|memory)" "$RUN/$4.log" | cut -c1-700
  grep -E "Maximum resident|Elapsed|\"fla\"" "$RUN/$4.log"
  (( rc == 0 )) || { echo "== $4 failed rc=$rc"; grep -v -i warn "$RUN/$4.log" | tail -25; }
  return $rc
}

if has train; then
  FLA=${FLA:-1}
  echo "== $(date -Is) train fla=$FLA steps=$STEPS"
  if ! train_run "$FLA" "$STEPS" "$ADIR" train; then
    (( FLA == 1 )) || exit 3
    echo "== retrying on the torch path"; FLA=0
    train_run 0 "$STEPS" "$ADIR" train || exit 3
  fi
  if [[ -n "${ALT_STEPS:-4}" && "${ALT_STEPS:-4}" != 0 && $FLA == 1 ]]; then
    echo "== $(date -Is) torch-path comparison, ${ALT_STEPS:-4} steps"
    train_run 0 "${ALT_STEPS:-4}" "$SW/adapters/_test/alt-$SLURM_JOB_ID" train_torch || true
  fi
fi

if has merge; then
  echo "== $(date -Is) merge"
  /usr/bin/time -v ../../ctr python ../serving/merge_adapter.py --base "$MODEL" --adapter "$ADIR/adapter" \
      --out "$CK" --overwrite --notes "pipeline smoke: $STEPS steps on synthetic filler thinking; not for evals" \
      > "$RUN/merge.log" 2>&1 || { echo "== merge failed"; tail -40 "$RUN/merge.log"; exit 4; }
  grep -E "^\[merge\]|total_s|peak_rss|Maximum resident|Elapsed" "$RUN/merge.log"
fi

serve_one() {  # $1 = path or HF id, $2 = served name, $3 = tag
  local PORT=$(( 20000 + SLURM_JOB_ID % 20000 )) SPID T0
  T0=$(date +%s)
  ../../ctr vllm serve "$1" --served-model-name "$2" --host 127.0.0.1 --port "$PORT" \
      --max-model-len 8192 --language-model-only --kv-cache-memory-bytes 16G \
      --gpu-memory-utilization 0.75 --safetensors-load-strategy eager \
      --reasoning-parser qwen3 --seed 0 \
      --speculative-config '{"method":"mtp","num_speculative_tokens":1}' \
      < /dev/null > "$RUN/vllm_$3.log" 2>&1 &
  SPID=$!
  local READY=0
  for _ in $(seq 1 1500); do
    kill -0 "$SPID" 2>/dev/null || break
    curl -sf -o /dev/null "http://127.0.0.1:$PORT/health" && { READY=1; break; }
    sleep 1
  done
  echo "== $(date -Is) $3 ready=$READY startup_s=$(( $(date +%s) - T0 ))"
  grep -i -E "speculative|mtp|drafter|Loading weights took|model weights took|error" "$RUN/vllm_$3.log" | grep -v -i warn | head -15 | cut -c1-300
  if (( READY )); then
    ../../ctr python smoke_client.py --base-url "http://127.0.0.1:$PORT/v1" --model "$2" \
        --out "$RUN/serve_$3.json" 2>&1 | cut -c1-600
    grep -E "SpecDecoding metrics|Mean acceptance length|Accepted:" "$RUN/vllm_$3.log" | tail -3 | cut -c1-400
  else
    tail -30 "$RUN/vllm_$3.log"
  fi
  kill -INT "$SPID" 2>/dev/null
  for _ in $(seq 1 60); do kill -0 "$SPID" 2>/dev/null || break; sleep 1; done
  kill -9 "$SPID" 2>/dev/null
  pkill -u "$USER" -f "vllm serve .*--port $PORT" 2>/dev/null
  sleep 5
}

settle_mem() {  # flush + drop page cache of both models, wait (<=3 min) for the last server's memory
  sync
  ../../ctr python -c "import sys; from common import drop_page_cache as d; [d(m) for m in sys.argv[1:]]" "$CK" "$MODEL"
  for _ in $(seq 1 36); do
    (( $(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo) >= 105 )) && break
    sleep 5
  done
  free -g | sed -n 2p
}

if has serve; then
  # Unified memory: page cache from training/merging, and a server that is still exiting, count as
  # "used" in vLLM's startup check (job 829: 96.3 of 123.8 GiB free < 0.85; job 834: 75.8 free when
  # the base launched right after the merged server). util 0.75 is only that check; the KV cache
  # is fixed by --kv-cache-memory-bytes.
  [[ -z "${SERVE_WHAT:-}" ]] && { SERVE_WHAT=merged; [[ "${COMPARE_BASE:-0}" == 1 ]] && SERVE_WHAT=merged,base; }
  for what in ${SERVE_WHAT//,/ }; do
    settle_mem
    case $what in
      merged) serve_one "$CK" "$KEY" merged ;;
      base)   serve_one "$MODEL" ornith9b-bf16-base base ;;
    esac
  done
fi
rm -rf "$VLLM_CACHE_ROOT"
echo "== $(date -Is) done"
