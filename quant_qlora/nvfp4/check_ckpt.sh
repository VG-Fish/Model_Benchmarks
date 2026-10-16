#!/bin/bash
#SBATCH -A mithuna
#SBATCH -p gb10
#SBATCH --gres=gpu:1
#SBATCH -c 20
#SBATCH -t 01:00:00
#SBATCH -J q4-check
#SBATCH -o /home/gopal21/AI_ECE_Tutor/Model_Benchmarks/quant_qlora/nvfp4/logs/%x-%j.out
#
# Check one NVFP4 checkpoint on a GB10 node:
#   sbatch quant_qlora/nvfp4/check_ckpt.sh <ckpt dir> [<bf16 reference dir|HF id>]
#   (or `bash quant_qlora/nvfp4/check_ckpt.sh ...` inside an existing allocation; pipeline.sbatch does)
# 1. If the bf16 reference answers (results/ref/<model>-bf16-<train>.json) are missing and a reference
#    model is given, serve it (no MTP) and answer the 24-question set at temperature 0.
# 2. Serve the checkpoint with MTP k=$MTP_K (default 1), answer the same set, scrape spec-decode counters.
# 3. check_ckpt.py report -> results/<key>/check.md|json: FP4 kernel line from the vLLM log, MTP
#    acceptance (> 0 required), pass rates side by side and answer agreement with bf16.
set -uo pipefail
CKPT=${1:?usage: check_ckpt.sh <ckpt dir> [<bf16 reference dir|id>]}
REF_SRC=${2:-}
ROOT=/home/gopal21/AI_ECE_Tutor/Model_Benchmarks
NV=$ROOT/quant_qlora/nvfp4
cd "$ROOT" || exit 1
source "$NV/serve_lib.sh"

MTP_K=${MTP_K:-1}
CONC=${EVAL_CONC:-8}
MAXTOK=${EVAL_MAX_TOKENS:-1024}
META=$CKPT/sweep_meta.json
KEY=$(./ctr python -c "import json;print(json.load(open('$META'))['key'])" 2>/dev/null || basename "$CKPT")
MODEL=$(./ctr python -c "import json;print(json.load(open('$META'))['model'])" 2>/dev/null || echo "${KEY%%-*}")
TRAIN=$(./ctr python -c "import json;print(json.load(open('$META'))['train'])" 2>/dev/null || echo base)
REF_KEY=$MODEL-bf16-$TRAIN
REF_JSON=${REF_JSON:-$NV/results/ref/$REF_KEY.json}
RES=$NV/results/$KEY
mkdir -p "$RES" "$NV/results/ref"
if [[ -n "${EXT_MEMCSV:-}" ]]; then MEMCSV=$EXT_MEMCSV; OWN_SAMPLER=0   # pipeline.sbatch's sampler
else MEMCSV=$RES/mem.csv; mem_sampler_start "$MEMCSV"; OWN_SAMPLER=1; fi
trap 'vllm_stop; (( OWN_SAMPLER )) && kill $SAMPLER 2>/dev/null; (( OWN_SAMPLER )) && rm -rf "$VLLM_CACHE_ROOT"' EXIT
trap 'exit 143' TERM INT
echo "== $(date -Is) check $KEY ckpt=$CKPT ref=$REF_JSON (src ${REF_SRC:-none}) job=${SLURM_JOB_ID:-} node=$(hostname) mtp_k=$MTP_K"

if [[ ! -s $REF_JSON && -n $REF_SRC ]]; then
  vllm_start "$REF_SRC" "$REF_KEY" "$NV/results/ref/$REF_KEY.vllm.log" || exit 3
  ./ctr python "$NV/check_ckpt.py" eval --base-url "$BASE_URL" --model "$REF_KEY" --out "$REF_JSON" \
      --conc "$CONC" --max-tokens "$MAXTOK" || exit 4
  vllm_stop
fi

T_A=$(date +%s)
vllm_start "$CKPT" "$KEY" "$RES/vllm_server.log" \
  --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP_K}" || exit 5
./ctr python "$NV/check_ckpt.py" metrics --base-url "$BASE_URL" --out "$RES/metrics_before.json"
./ctr python "$NV/check_ckpt.py" eval --base-url "$BASE_URL" --model "$KEY" --out "$RES/answers.json" \
    --conc "$CONC" --max-tokens "$MAXTOK" || exit 6
./ctr python "$NV/check_ckpt.py" metrics --base-url "$BASE_URL" --out "$RES/metrics_after.json"
T_B=$(date +%s)
sleep 12   # let the periodic SpecDecoding log line land
vllm_stop
PEAK=$(mem_peak "$MEMCSV" "$T_A" "$T_B")
W_GIB=$(du -scL "$CKPT"/*.safetensors | tail -1 | awk '{printf "%.1f", $1/1048576}')
EXTRA=$(printf '{"mtp_k": %s, "serving_mem_gib": %s, "weights_gib": %s, "startup_s": %s, "job_note": "Slurm job %s on %s, %s; KV pool %s, eval conc %s, max_tokens %s."}' \
  "$MTP_K" "${PEAK:-null}" "$W_GIB" "${STARTUP_S:-null}" "${SLURM_JOB_ID:-?}" "$(hostname)" "$(date -u +%Y-%m-%dT%H:%MZ)" "${KV_BYTES:-24G}" "$CONC" "$MAXTOK")
./ctr python "$NV/check_ckpt.py" report --key "$KEY" --ckpt "$CKPT" --cand "$RES/answers.json" --ref "$REF_JSON" \
    --server-log "$RES/vllm_server.log" --metrics-before "$RES/metrics_before.json" \
    --metrics-after "$RES/metrics_after.json" --extra "$EXTRA" --out "$RES/check"
echo "== $(date -Is) check done: $RES/check.md"
