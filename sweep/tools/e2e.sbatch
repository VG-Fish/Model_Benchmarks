#!/bin/bash
#SBATCH -A mithuna
#SBATCH -p gb10
#SBATCH --gres=gpu:1
#SBATCH -c 20
#SBATCH -t 01:40:00
#SBATCH -J mcp-e2e
#SBATCH -o /home/gopal21/AI_ECE_Tutor/Model_Benchmarks/sweep/tools/e2e_results/logs/%x-%j.out
#
# End-to-end MCP tool check on one GB10 node: serve Ornith-9B with the harness's serve library
# (sweep/serve_lib.sh, tool flags from sweep/serve.py), then ask the 8 e2e questions
#   tools / thinking off / conc 1, twice      -> determinism (answers + tool logs identical)
#   no tools / thinking off / conc 1          -> accuracy without tools
#   tools and no tools / thinking on (budget 2048) / conc 8 -> reasoning + tool parser together
# then relaunch with the other tool-parser name and repeat the first pass.
#   sbatch sweep/tools/e2e.sbatch          (from the repo root on rowdy)
#   MODE=parser REF=sweep/tools/e2e_results/<job>/tools_off_r1.jsonl sbatch -t 00:30:00 sweep/tools/e2e.sbatch
#     only the PARSER_B launch + first pass, compared with REF
#   MODE=pair sbatch -t 00:40:00 sweep/tools/e2e.sbatch
#     PARSER_A launch + first pass, relaunch on the same node with PARSER_B + first pass, compare
set -uo pipefail
ROOT=/home/gopal21/AI_ECE_Tutor/Model_Benchmarks
cd "$ROOT" || exit 1
KEY=${KEY:-ornith9b-bf16-base}
PARSER_A=${PARSER_A:-qwen3_coder}
PARSER_B=${PARSER_B:-qwen3_xml}
OUT=sweep/tools/e2e_results/$SLURM_JOB_ID
mkdir -p "$OUT"
export SWEEP_KEEP_CACHE=1     # second launch reuses the compile cache; removed at the end
# shellcheck disable=SC1091
source sweep/serve_lib.sh

run() {  # run TAG MODE THINKING CONC [e2e_run args...]
  local tag=$1 mode=$2 think=$3 conc=$4; shift 4
  echo "== $(date -Is) pass $tag"
  ./ctr python -m sweep.tools.e2e_run run --base-url "$SWEEP_BASE_URL" --model "$KEY" \
    --mode "$mode" --thinking "$think" --conc "$conc" --tag "$tag" \
    --deadline-epoch $(( SWEEP_JOB_END - 480 )) --out "$OUT/$tag.jsonl" "$@" > "$OUT/$tag.log" 2>&1
  local rc=$?
  tail -n 2 "$OUT/$tag.log"
  return $rc
}

# GB10 unified memory comes back slowly after a server exits; vLLM's startup check needs
# 0.85 x 124 GiB free, so wait for it before a relaunch (job 837's second launch failed on this).
wait_mem_free() {
  local need_kib=$(( 108 * 1024 * 1024 )) t0; t0=$(date +%s)
  while (( $(awk '/MemAvailable/ {print $2}' /proc/meminfo) < need_kib && $(date +%s) - t0 < 300 )); do sleep 5; done
  echo "== MemAvailable $(awk '/MemAvailable/ {printf "%.1f", $2/1048576}' /proc/meminfo) GiB after $(( $(date +%s) - t0 )) s"
}
MODE=${MODE:-full}
if [[ $MODE == pair ]]; then
  TOOL_PARSER=$PARSER_A sweep_serve_start "$KEY" 0 "$OUT/server_$PARSER_A" tools || exit 2
  sweep_serve_wait || exit 3
  run "tools_off_${PARSER_A}" tools off 1
  sweep_serve_stop
  wait_mem_free
  TOOL_PARSER=$PARSER_B sweep_serve_start "$KEY" 0 "$OUT/server_$PARSER_B" tools || exit 2
  sweep_serve_wait || exit 3
  run "tools_off_${PARSER_B}" tools off 1
  sweep_serve_stop
  rm -rf "$VLLM_CACHE_ROOT"
  ./ctr python -m sweep.tools.e2e_run compare "$OUT/tools_off_${PARSER_A}.jsonl" \
    "$OUT/tools_off_${PARSER_B}.jsonl" | tee "$OUT/compare_${PARSER_A}_${PARSER_B}.json"
  echo "== $(date -Is) done"
  exit 0
fi
if [[ $MODE == parser ]]; then
  REF=${REF:?MODE=parser needs REF=<tools_off_r1.jsonl from a full run>}
  TOOL_PARSER=$PARSER_B sweep_serve_start "$KEY" 0 "$OUT/server_$PARSER_B" tools || exit 2
  sweep_serve_wait || exit 3
  run "tools_off_${PARSER_B}" tools off 1
  sweep_serve_stop
  rm -rf "$VLLM_CACHE_ROOT"
  ./ctr python -m sweep.tools.e2e_run compare "$REF" "$OUT/tools_off_${PARSER_B}.jsonl" \
    | tee "$OUT/compare_ref_${PARSER_B}.json"
  grep -iE "tool choice|tool_call_parser" "$OUT/server_$PARSER_B/vllm_server.log" | head -n 3 | cut -c1-250
  echo "== $(date -Is) done"
  exit 0
fi

TOOL_PARSER=$PARSER_A sweep_serve_start "$KEY" 0 "$OUT/server_$PARSER_A" tools || exit 2
sweep_serve_wait || exit 3
run tools_off_r1 tools off 1
run tools_off_r2 tools off 1
run notools_off notools off 1
run tools_on_c8 tools on 8 --budget 2048 --max-tokens 6144 \
  || run tools_on_c8 tools on 8 --max-tokens 6144           # no budget if the server rejects it
run notools_on_c8 notools on 8 --budget 2048 --max-tokens 6144 \
  || run notools_on_c8 notools on 8 --max-tokens 6144
sweep_serve_stop

if (( $(date +%s) < SWEEP_JOB_END - 900 )); then
  wait_mem_free
  TOOL_PARSER=$PARSER_B sweep_serve_start "$KEY" 0 "$OUT/server_$PARSER_B" tools || exit 2
  sweep_serve_wait && run tools_off_${PARSER_B} tools off 1
  sweep_serve_stop
fi
rm -rf "$VLLM_CACHE_ROOT"

echo "== compare / report"
E2E="./ctr python -m sweep.tools.e2e_run"
$E2E compare "$OUT/tools_off_r1.jsonl" "$OUT/tools_off_r2.jsonl" > "$OUT/compare_r1_r2.json"
[[ -f "$OUT/tools_off_${PARSER_B}.jsonl" ]] && \
  $E2E compare "$OUT/tools_off_r1.jsonl" "$OUT/tools_off_${PARSER_B}.jsonl" > "$OUT/compare_${PARSER_A}_${PARSER_B}.json"
$E2E report "$OUT"/*.jsonl > "$OUT/report.jsonl"
cat "$OUT"/compare_*.json "$OUT/report.jsonl"
for d in "$OUT"/server_*; do
  echo "== $d: tool/parser lines"
  grep -iE "tool.?(call|parser)|auto.tool|reasoning.parser" "$d/vllm_server.log" | grep -v "POST" | head -n 8
  grep -icE "error|traceback" "$d/vllm_server.log"
done
echo "== $(date -Is) done"
