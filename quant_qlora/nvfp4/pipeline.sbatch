#!/bin/bash
#SBATCH -A mithuna
#SBATCH -p gb10
#SBATCH --gres=gpu:1
#SBATCH -c 20
#SBATCH -t 02:00:00
#SBATCH -J q4-pipe
#SBATCH -o /home/gopal21/AI_ECE_Tutor/Model_Benchmarks/quant_qlora/nvfp4/logs/%x-%j.out
#
# Phase 1 NVFP4 base checkpoint for one model, end to end on one GB10 node:
#   sbatch -J q4-ornith9b -t 01:30:00 quant_qlora/nvfp4/pipeline.sbatch ornith9b
#   sbatch -J q4-swift27b -t 03:00:00 quant_qlora/nvfp4/pipeline.sbatch swift27b
# Stages (env STAGES, default calib,quant,check; each skips when its output exists):
#   calib  serve the bf16 model (vLLM, no MTP); make_calib.py -> calib/<model>/calib.jsonl; answer the
#          24-question set -> results/ref/<model>-bf16-base.json (the bf16 reference for check)
#   quant  quantize.py in .venv-modelopt -> ckpts/<key>/ (+ peak node memory from the sampler)
#   check  check_ckpt.sh <ckpt> -> results/<key>/check.md
# Env overrides: KEY, CALIB (calib.jsonl), CALIB_N, QUANT_ARGS (extra quantize.py flags), NO_REF=1.
set -uo pipefail
MODEL=${1:?usage: pipeline.sbatch <ornith9b|swift27b>}
ROOT=/home/gopal21/AI_ECE_Tutor/Model_Benchmarks
NV=$ROOT/quant_qlora/nvfp4
SW=/scratch/rowdy/gopal21/gb10_sweep
cd "$ROOT" || exit 1
source "$NV/serve_lib.sh"

case "$MODEL" in
  ornith9b) SRC=ukisai/Swift-1.5-Ornith-9B;   CYCLE='[{}]' ;;   # template ignores reasoning_effort
  swift27b) SRC=ukisai/Swift-1.5-Qwen3.8-27b; CYCLE='[{"reasoning_effort":"low"},{"reasoning_effort":"medium"},{}]' ;;  # {} = xhigh default
  *) echo "unknown model $MODEL"; exit 2 ;;
esac
STAGES=${STAGES:-calib,quant,check}
KEY=${KEY:-$MODEL-nvfp4-base}
CALIB_DIR=$SW/calib/$MODEL
CALIB=${CALIB:-$CALIB_DIR/calib.jsonl}
CKPT=$SW/ckpts/$KEY
REF_KEY=$MODEL-bf16-base
REF_JSON=$NV/results/ref/$REF_KEY.json
RUN=$NV/runs/$KEY-${SLURM_JOB_ID:-local}
mkdir -p "$RUN" "$NV/results/ref" "$NV/logs"
mem_sampler_start "$RUN/mem.csv"
export EXT_MEMCSV=$RUN/mem.csv
trap 'serve_cleanup' EXIT
trap 'exit 143' TERM INT
echo "== $(date -Is) job=${SLURM_JOB_ID:-} node=$(hostname) model=$MODEL src=$SRC key=$KEY stages=$STAGES"

has() { [[ ",$STAGES," == *",$1,"* ]]; }

for st in ${STAGES//,/ }; do
  case $st in
  calib)
    if [[ -s $CALIB_DIR/calib.jsonl && -s $REF_JSON ]]; then echo "== calib + ref exist, skip"; continue; fi
    T_A=$(date +%s)
    KV_BYTES=${CALIB_KV_BYTES:-32G} vllm_start "$SRC" "$REF_KEY" "$RUN/vllm_bf16.log" || exit 3
    if [[ ! -s $CALIB_DIR/calib.jsonl ]]; then
      ./ctr python "$NV/make_calib.py" --base-url "$BASE_URL" --served-model "$REF_KEY" --tokenizer "$SRC" \
          --out-dir "$CALIB_DIR" --think-kwargs-cycle "$CYCLE" --conc "${CALIB_CONC:-64}" 2>&1 | tee "$RUN/make_calib.log"
      [[ -s $CALIB_DIR/calib.jsonl ]] || { echo "== make_calib failed"; exit 4; }
    fi
    if [[ ! -s $REF_JSON ]]; then
      ./ctr python "$NV/check_ckpt.py" eval --base-url "$BASE_URL" --model "$REF_KEY" --out "$REF_JSON" \
          --conc "${EVAL_CONC:-8}" --max-tokens "${EVAL_MAX_TOKENS:-1024}" 2>&1 | tee "$RUN/ref_eval.log"
    fi
    vllm_stop
    echo "== calib stage $(( $(date +%s) - T_A ))s, peak node mem $(mem_peak "$RUN/mem.csv" "$T_A" "$(date +%s)") GiB"
    ;;
  quant)
    if [[ -s $CKPT/sweep_meta.json ]]; then echo "== $CKPT exists, skip quant"; continue; fi
    T_A=$(date +%s)
    # shellcheck disable=SC2086
    ./ctr .venv-modelopt/bin/python "$NV/quantize.py" --src "$SRC" --key "$KEY" --calib "$CALIB" \
        --calib-n "${CALIB_N:-512}" ${QUANT_ARGS:-} 2>&1 | tee "$RUN/quantize.log"
    T_B=$(date +%s)
    echo "== quant stage $(( T_B - T_A ))s, peak node mem $(mem_peak "$RUN/mem.csv" "$T_A" "$T_B") GiB (sampler, whole node)"
    [[ -s $CKPT/sweep_meta.json ]] || { echo "== quantize failed"; exit 5; }
    ;;
  check)
    if [[ -n "${NO_REF:-}" ]]; then bash "$NV/check_ckpt.sh" "$CKPT"; else bash "$NV/check_ckpt.sh" "$CKPT" "$SRC"; fi
    ;;
  *) echo "unknown stage $st"; exit 2 ;;
  esac
done
echo "== $(date -Is) pipeline done"
