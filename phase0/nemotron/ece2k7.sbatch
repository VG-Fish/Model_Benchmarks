#!/bin/bash
#SBATCH -A mithuna
#SBATCH -p gb10
#SBATCH --gres=gpu:1
#SBATCH -c 20
#SBATCH -t 03:00:00
#SBATCH -J ev-nemo-ece2k7
#SBATCH -o /home/gopal21/AI_ECE_Tutor/Model_Benchmarks/sweep/logs/%x-%j.out
# Dedicated original ECE 20007 benchmark, using already cached weights/runtime only.
# SWEEP_ROOT points to the isolated source checkout; RESULTS_ROOT is an absolute output path.
# One allocation keeps a no-drafter server alive for off eval, high pilot, then low/medium/high evals.
set -euo pipefail
ROOT=${SWEEP_ROOT:?SWEEP_ROOT must name the isolated benchmark source}
RESULTS_ROOT=${RESULTS_ROOT:?RESULTS_ROOT must name the absolute output directory}
cd "$ROOT"
source sweep/serve_lib.sh
sweep_env
export VLLM_USE_V2_MODEL_RUNNER=1
CKPT=nemo74b-iq2-base
MODEL_ID=nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB
REV=c6cc2e8ffa353403213d6b9b18aaf8eb684d705a
SNAP=${NEMO_SNAPSHOT:-$HOME/.cache/huggingface/hub/models--nvidia--NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB/snapshots/$REV}
EVAL=${EVAL_FILE:-evals/ece2k7.jsonl}
PORT=$(( 20000 + SLURM_JOB_ID % 20000 ))
BASE_URL=http://127.0.0.1:$PORT/v1
D=$RESULTS_ROOT/servers/$CKPT.dfl0-$SLURM_JOB_ID
mkdir -p "$D"
export SWEEP_SERVER_DIR=$D
SPID=""; SAMPLER=""; POLLER=""

descendants() {
  local child
  for child in $(pgrep -P "$1" 2>/dev/null || true); do
    echo "$child"
    descendants "$child"
  done
}
cleanup() {
  set +e
  curl -s -m 5 "$BASE_URL/../metrics" > "$D/metrics_end.txt" 2>/dev/null
  [[ -n "$POLLER" ]] && kill "$POLLER" 2>/dev/null
  if [[ -n "$SPID" ]]; then
    local pids=("$SPID") child
    while IFS= read -r child; do [[ -n "$child" ]] && pids+=("$child"); done < <(descendants "$SPID")
    kill -INT "${pids[@]}" 2>/dev/null
    for _ in $(seq 1 30); do
      kill -0 "$SPID" 2>/dev/null || break
      sleep 1
    done
    kill -KILL "${pids[@]}" 2>/dev/null
    wait "$SPID" 2>/dev/null
  fi
  [[ -n "$SAMPLER" ]] && kill "$SAMPLER" 2>/dev/null
  case "$VLLM_CACHE_ROOT" in /tmp/gopal21-vllm-cache-*) rm -rf -- "$VLLM_CACHE_ROOT" ;; esac
}
trap cleanup EXIT
trap 'exit 143' TERM INT

# Pin the cached revision, and record the heavyweight mixed-precision config by digest.
./ctr python - "$SNAP" "$EVAL" "$D" "$MODEL_ID" <<'PY'
import collections, hashlib, json, pathlib, sys
snapshot, evaluation, out = map(pathlib.Path, sys.argv[1:4])
config = json.loads((snapshot / "config.json").read_text())
index = json.loads((snapshot / "model.safetensors.index.json").read_text())
assert all((snapshot / shard).is_file() for shard in set(index["weight_map"].values()))
template = (snapshot / "chat_template.jinja").read_text()
assert "enable_thinking" in template and "medium_effort" in template
questions = [json.loads(line) for line in evaluation.read_text().splitlines() if line.strip()]
assert len(questions) == 72 and len({q["id"] for q in questions}) == 72
qconfig = config["quantization_config"]
evidence = {
    "hf_id": sys.argv[4], "checkpoint_path": str(snapshot), "hf_revision": snapshot.name,
    "eval_file": str(evaluation.resolve()), "eval_sha256": hashlib.sha256(evaluation.read_bytes()).hexdigest(),
    "config_sha256": hashlib.sha256((snapshot / "config.json").read_bytes()).hexdigest(),
    "template_sha256": hashlib.sha256((snapshot / "chat_template.jinja").read_bytes()).hexdigest(),
    "architectures": config["architectures"], "quant_method": qconfig.get("quant_method"),
    "quant_algo": qconfig.get("quant_algo"),
    "quant_layer_counts": dict(collections.Counter(v.get("quant_algo") for v in qconfig.get("quantized_layers", {}).values())),
    "runtime": "ctr-nightly; B12X; FlashInfer; fp8 KV", "kv_cache_dtype": "fp8", "kv_cache_bytes": "32G",
}
(out / "checkpoint_provenance.json").write_text(json.dumps(evidence, indent=2) + "\n")
PY
sweep_gpu_ready "$SNAP"
ARGS=("$SNAP" --served-model-name "$CKPT" --host 127.0.0.1 --port "$PORT"
  --trust-remote-code --load-format auto --tensor-parallel-size 1
  --max-model-len 16384 --max-num-seqs 16 --enable-chunked-prefill
  --kv-cache-dtype fp8 --kv-cache-memory-bytes 32G --gpu-memory-utilization "$SWEEP_GPU_UTIL"
  --safetensors-load-strategy eager --no-enable-prefix-caching --language-model-only
  --linear-backend b12x --moe-backend b12x --attention-backend FLASHINFER
  --mamba-backend flashinfer --mamba-ssm-cache-dtype bfloat16 --mamba-cache-dtype bfloat16
  --reasoning-parser-plugin "$SNAP/ultra_v3_reasoning_parser.py" --reasoning-parser ultra_v3 --seed 0)
printf '%s\n' "${ARGS[@]}" > "$D/serve_args.txt"
printf '%q ' ./ctr-nightly vllm serve "${ARGS[@]}" > "$D/serve_cmd.txt"
printf '\n' >> "$D/serve_cmd.txt"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader > "$D/gpu.txt"
./ctr python quant_qlora/quant_compare/mem_sampler.py --out "$D/mem_samples.csv" --interval 1 \
  </dev/null > "$D/sampler.log" 2>&1 & SAMPLER=$!
sleep 5
T_LAUNCH=$(date +%s.%N)
./ctr-nightly vllm serve "${ARGS[@]}" </dev/null > "$D/vllm_server.log" 2>&1 & SPID=$!
while ! curl -sf -o /dev/null "http://127.0.0.1:$PORT/health"; do
  kill -0 "$SPID" 2>/dev/null || { tail -n 60 "$D/vllm_server.log"; exit 2; }
  if (( $(date +%s) - ${T_LAUNCH%.*} > ${STARTUP_TIMEOUT_S:-2400} || $(date +%s) > SWEEP_JOB_END - 600 )); then
    echo "Nemotron startup/deadline limit reached"; exit 3
  fi
  sleep 2
done
T_READY=$(date +%s.%N)
./ctr python - "$D" "$T_LAUNCH" "$T_READY" "$BASE_URL" "$PORT" "$SLURM_JOB_ID" "$SWEEP_JOB_END" <<'PY'
import json, pathlib, socket, sys
out = pathlib.Path(sys.argv[1])
meta = json.loads((out / "checkpoint_provenance.json").read_text())
meta.update(ckpt_key="nemo74b-iq2-base", spec="dfl0", dflash_k=0, k=0, ready=1,
            t_launch=float(sys.argv[2]), t_ready=float(sys.argv[3]), base_url=sys.argv[4],
            port=int(sys.argv[5]), job_id=sys.argv[6], job_end=int(sys.argv[7]), node=socket.gethostname(), server_dir=str(out))
(out / "server.json").write_text(json.dumps(meta, indent=2) + "\n")
PY
curl -sf "http://127.0.0.1:$PORT/metrics" > "$D/metrics_start.txt"
(while kill -0 "$SPID" 2>/dev/null; do
  curl -s -m 3 "http://127.0.0.1:$PORT/metrics" | sed "s/^/$(date +%s.%N) /"
  sleep 2
done) > "$D/metrics_poll.log" 2>/dev/null & POLLER=$!

EV() {
  ./ctr python -m phase0.nemotron.nemo_eval --spec dfl0 --conc 8 --base-url "$BASE_URL" \
    --server-dir "$D" --eval-file "$EVAL" --results-root "$RESULTS_ROOT" \
    --deadline-epoch "$(( SWEEP_JOB_END - 420 ))" "$@"
}
# Baseline is collected first; pilot budgets use this dataset rather than old placeholder data.
EV --kind eval --levels off
EV --kind pilot --levels high
LOW=$(./ctr python - "$RESULTS_ROOT" "$EVAL" "$D" "$SLURM_JOB_ID" <<'PY'
import hashlib, json, pathlib, sys
from sweep.summarize_run import pct
root, evaluation, server = map(pathlib.Path, sys.argv[1:4])
pilots = sorted((root / "runs/nemo74b-iq2-base.high.dfl0").glob("pilot-*/run_meta.json"))
pilot = next(p.parent for p in reversed(pilots) if json.loads(p.read_text()).get("job_id") == sys.argv[4])
meta = json.loads((pilot / "run_meta.json").read_text())
records = [json.loads(line) for line in (pilot / "records.jsonl").read_text().splitlines()]
questions = [json.loads(line) for line in evaluation.read_text().splitlines() if line.strip()]
assert meta["complete"] and not meta["n_errors"] and meta["concurrency"] == 8 and len(records) == 30
assert meta["eval_sha256_16"] == hashlib.sha256(evaluation.read_bytes()).hexdigest()[:16]
assert {r["question_id"] for r in records} == {q["id"] for q in questions[:30]}
assert all(not r["error"] and isinstance(r.get("reasoning_tokens"), int) for r in records)
thinking = [r["reasoning_tokens"] for r in records]
budget = {"p25": max(1, round(pct(thinking, 25))), "median": max(1, round(pct(thinking, 50))),
          "n": len(thinking), "source_run": str(pilot), "eval_sha256": hashlib.sha256(evaluation.read_bytes()).hexdigest(),
          "cap_tokens": 4096, "medium_mechanism": "native medium_effort", "low_effort": False}
(root / "budgets_nemo74b.json").write_text(json.dumps({"nemo74b": budget}, indent=2) + "\n")
print(budget["p25"])
PY
)
EV --kind eval --levels low --low-budget "$LOW"
EV --kind eval --levels medium,high
# Check completion, grade coverage and provenance for every full run from this allocation.
./ctr python - "$RESULTS_ROOT" "$D" "$SLURM_JOB_ID" <<'PY'
import json, pathlib, sys
root, server = map(pathlib.Path, sys.argv[1:3])
provenance = json.loads((server / "checkpoint_provenance.json").read_text())
levels = set()
for p in (root / "runs").glob("nemo74b-iq2-base.*.dfl0/*/run_meta.json"):
    meta = json.loads(p.read_text())
    if meta.get("job_id") != sys.argv[3]: continue
    meta.update(checkpoint_path=provenance["checkpoint_path"], hf_revision=provenance["hf_revision"],
                checkpoint_provenance=str(server / "checkpoint_provenance.json"),
                kv_cache_dtype="fp8", kv_cache_bytes="32G", runtime=provenance["runtime"])
    p.write_text(json.dumps(meta, indent=2) + "\n")
    if meta["kind"] != "eval": continue
    grade = json.loads((p.parent / "grades_meta.json").read_text())
    assert meta["complete"] and not meta["n_errors"] and meta["n_done"] == 72
    assert grade["n_records"] == grade["n_graded"] == 72 and grade["n_ungraded"] == 0
    levels.add(meta["level"])
    print(meta["config_id"], grade["n_pass"], "/72", p.parent)
assert levels == {"off", "low", "medium", "high"}, levels
PY
echo "== Nemotron ECE2k7 complete job=$SLURM_JOB_ID"
