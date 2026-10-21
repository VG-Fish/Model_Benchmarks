"""Isolated, resumable workers for newly downloaded ECE 2k7 model candidates.

No downloads or Slurm submissions occur here. The orchestrator stages immutable
snapshots and download receipts, then runs one worker or a sequential key queue.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone

from sweep.summarize_run import pct, score_records

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "results/additional-ece2k7-20261019"
PROTECTED_FLAGS = {
    "--served-model-name", "--host", "--port", "--max-model-len",
    "--kv-cache-memory-bytes", "--gpu-memory-utilization", "--seed",
    "--enable-prefix-caching", "--no-enable-prefix-caching",
    "--speculative-config", "--max-num-seqs", "--reasoning-parser",
    "--safetensors-load-strategy", "--enforce-eager", "--no-enforce-eager",
    "--tensor-parallel-size",
}


def read_json(path: Path):
    return json.loads(path.read_text())


def atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_artifact(manifest: Path, key: str) -> dict:
    data = read_json(manifest)
    if data.get("schema_version") != 1 or not isinstance(data.get("artifacts"), list):
        raise ValueError("manifest must have schema_version 1 and artifacts list")
    entries = data["artifacts"]
    keys = [entry.get("key") for entry in entries]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate manifest keys")
    found = [entry for entry in entries if entry.get("key") == key]
    if len(found) != 1:
        raise ValueError(f"unknown artifact key: {key}")
    artifact = found[0]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", key):
        raise ValueError("artifact key must be a simple file-safe name")
    if not re.fullmatch(r"[0-9a-f]{40}", artifact.get("revision", "")):
        raise ValueError(f"{key}: revision must be a pinned 40-character commit")
    if not isinstance(artifact.get("repo_id"), str) or "/" not in artifact["repo_id"]:
        raise ValueError("repo_id must name the publisher and repository")
    launch = artifact.get("launch", {})
    if not all(isinstance(launch.get(field), str) and launch[field]
               for field in ("family", "mode", "parser")):
        raise ValueError(f"{key}: launch.family/mode/parser are required")
    flags = launch.get("flags", [])
    if not isinstance(flags, list) or not all(isinstance(flag, str) for flag in flags):
        raise ValueError("launch.flags must be a list of arguments")
    if any(flag.split("=", 1)[0] in PROTECTED_FLAGS for flag in flags):
        raise ValueError(f"{key}: launch flags cannot replace the fixed benchmark protocol")
    env = launch.get("env", {})
    if not isinstance(env, dict) or not all(isinstance(k, str) and isinstance(v, str)
                                          for k, v in env.items()):
        raise ValueError("launch.env must contain string values")
    return artifact


def verify_receipt(artifact: dict, checkpoint: Path, receipt_path: Path) -> dict:
    receipt = read_json(receipt_path)
    if not (receipt.get("complete") is True or receipt.get("status") == "complete"):
        raise ValueError("download receipt is incomplete")
    for field in ("key", "repo_id", "revision"):
        if receipt.get(field) != artifact.get(field):
            raise ValueError(f"download receipt {field} mismatch")
    if Path(receipt.get("snapshot_path", "")).resolve() != checkpoint.resolve():
        raise ValueError("download receipt snapshot path mismatch")
    return receipt


def serve_command(artifact: dict, checkpoint: Path, ctr: Path, port: int,
                  gpu_util: float = 0.85) -> list[str]:
    launch = artifact["launch"]
    parser = ["--reasoning-parser", launch["parser"]] if launch["parser"] != "none" else []
    return [str(ctr), "vllm", "serve", str(checkpoint),
            "--served-model-name", artifact["key"], "--host", "127.0.0.1", "--port", str(port),
            "--max-model-len", "16384", "--language-model-only",
            "--kv-cache-memory-bytes", "32G", "--gpu-memory-utilization", f"{gpu_util:.2f}",
            "--safetensors-load-strategy", "eager", "--enforce-eager",
            "--no-enable-prefix-caching", "--max-num-seqs", "8", "--seed", "0", "--tensor-parallel-size", "1",
            *parser, *launch.get("flags", [])]


def validate_run(run_dir: Path, eval_file: Path, key: str, *, kind: str = "eval",
                 limit: int = 0, strict: bool = True) -> dict:
    """Independently reject completion markers without actual graded answer coverage."""
    errors = []
    try:
        items = [json.loads(line) for line in eval_file.read_text().splitlines() if line.strip()]
        expected = [item["id"] for item in (items[:limit] if limit else items)]
        if len(expected) != len(set(expected)) or (kind == "eval" and len(expected) != 72):
            raise ValueError("evaluation requires 72 unique source question IDs")
        meta = read_json(run_dir / "run_meta.json")
        records = [json.loads(line) for line in (run_dir / "records.jsonl").read_text().splitlines()
                   if line.strip()]
        grades = [json.loads(line) for line in (run_dir / "grades.jsonl").read_text().splitlines()
                  if line.strip()]
        summary = read_json(run_dir / "summary.json")
        if meta.get("complete") is not True or (strict and meta.get("n_errors") != 0):
            errors.append("run metadata is incomplete or contains errors")
        if meta.get("ckpt_key") != key or meta.get("kind") != kind:
            errors.append("run identity/kind mismatch")
        if meta.get("eval_sha256") != hashlib.sha256(eval_file.read_bytes()).hexdigest():
            errors.append("evaluation fingerprint mismatch")
        pairs = [(record.get("question_id"), record.get("seed")) for record in records]
        if len(pairs) != len(expected) or set(pairs) != {(qid, 0) for qid in expected}:
            errors.append("record coverage does not contain each expected question exactly once")
        if meta.get("n_done") != len(expected):
            errors.append("run metadata count mismatch")
        if any(record.get("kind") != kind for record in records):
            errors.append("record kind mismatch")
        quality_count = sum(bool(record.get("error")) or record.get("finish_reason") != "stop"
                            or not str(record.get("answer_text") or "").strip() for record in records)
        if strict and quality_count:
            errors.append("invalid, capped, empty, or failed answer")
        grade_ids = [grade.get("question_id") for grade in grades]
        if len(grade_ids) != len(expected) or set(grade_ids) != set(expected):
            errors.append("grade coverage mismatch")
        if any(not isinstance(grade.get("score"), (int, float))
               or isinstance(grade.get("score"), bool)
               or not math.isfinite(grade["score"]) or not 0 <= grade["score"] <= 1
               for grade in grades):
            errors.append("ungraded or invalid score")
        if summary.get("grade_error"):
            errors.append("summary grade error")
        score, n_scored = score_records(records, grades)
        saved_score = summary.get("eval_score")
        if (n_scored != len(expected) or score is None
                or not isinstance(saved_score, (int, float)) or isinstance(saved_score, bool)
                or not math.isfinite(saved_score)
                or not math.isclose(saved_score, score, rel_tol=0, abs_tol=0.000051)):
            errors.append("summary score disagrees with record grades")
        durations = [record.get("total_s") for record in records if not record.get("error")]
        valid_durations = all(isinstance(value, (int, float)) and not isinstance(value, bool)
                              and math.isfinite(value) and value >= 0 for value in durations)
        latency = pct(durations, 90) if valid_durations else None
        saved_latency = summary.get("p90_total_s")
        if (not valid_durations or (latency is None and saved_latency is not None)
                or (latency is not None and (not isinstance(saved_latency, (int, float))
                    or isinstance(saved_latency, bool) or not math.isfinite(saved_latency)
                    or not math.isclose(saved_latency, latency, rel_tol=0, abs_tol=0.000051)))):
            errors.append("summary latency disagrees with finite record timings")
        return {"complete": not errors, "errors": errors, "n_records": len(records), "quality_errors": quality_count,
                "score": score, "p90_total_s": latency}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {"complete": False, "errors": [str(exc)]}


def stop_process(process: subprocess.Popen | None) -> None:
    """Stop only the process group created by this worker, including engine children."""
    if process is None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)


def server_ready(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            return response.status == 200
    except (OSError, ValueError):
        return False


def run_logged(command: list[str], log: Path, env: dict, timeout: float, *, allow_nonzero: bool = False) -> str:
    with log.open("w") as output:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=output,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = process.wait(timeout=max(0.01, timeout))
            atomic_json(log.with_suffix(".exit.json"), {"returncode": code})
            if code and not allow_nonzero:
                raise ValueError(f"command exited {code}; see {log}")
        except BaseException:
            stop_process(process)
            raise
    return log.read_text(errors="replace")


def evaluator_command(args, artifact: dict, server_dir: Path, kind: str) -> list[str]:
    launch = artifact["launch"]
    checkpoint = (args.checkpoint or args.checkpoint_root / artifact["key"]).resolve()
    command = [str(args.ctr_path), "python3", "-m", "sweep.additional_eval",
               "--model", str(checkpoint), "--family", launch["family"],
               "--checkpoint-key", artifact["key"], "--served-name", artifact["key"],
               "--base-url", f"http://127.0.0.1:{args.port}/v1",
               "--eval-file", str(args.eval_file.resolve()), "--out-root", str(args.results_root.resolve()),
               "--mode", launch["mode"], "--parser", launch["parser"],
               "--fmt", artifact.get("format", "unknown"), "--server-dir", str(server_dir),
               "--answer-cap", "2048", "--thinking-cap", "4096", "--concurrency", "8",
               "--seed", "0", "--sampling", "greedy", "--kind", kind]
    if kind == "smoke":
        command += ["--limit", "3"]
    if launch.get("request_extras") is not None:
        command += ["--request-extras", json.dumps(launch["request_extras"])]
    if args.deadline_epoch:
        command += ["--deadline-epoch", str(args.deadline_epoch)]
    return command


def execute_one(args, artifact: dict, *, healthcheck=server_ready) -> dict:
    key = artifact["key"]
    checkpoint = (args.checkpoint or args.checkpoint_root / key).resolve()
    receipt_root = args.receipt_root or args.checkpoint_root / "downloads"
    receipt = verify_receipt(artifact, checkpoint, receipt_root / f"{key}.json")
    if not checkpoint.is_dir() or not any((checkpoint / filename).is_file()
                                         for filename in ("config.json", "params.json")):
        raise ValueError(f"checkpoint configuration missing: {checkpoint}")
    if not next(checkpoint.rglob("*.safetensors"), None):
        raise ValueError(f"checkpoint has no safetensors weights: {checkpoint}")
    fingerprint = hashlib.sha256(json.dumps(artifact, sort_keys=True).encode()).hexdigest()
    eval_hash = hashlib.sha256(args.eval_file.read_bytes()).hexdigest()
    worker_dir = args.results_root / "workers"
    worker_dir.mkdir(parents=True, exist_ok=True)
    status_path = worker_dir / f"{key}.json"
    with (worker_dir / f"{key}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"another worker already owns {key}") from exc
        try:
            previous = read_json(status_path)
        except (OSError, ValueError):
            previous = {}
        if (previous.get("status") in {"complete", "quality_issue"} and previous.get("artifact_sha256") == fingerprint
                and previous.get("eval_sha256") == eval_hash
                and previous.get("checkpoint_path") == str(checkpoint)):
            verified = validate_run(Path(previous["run_dir"]), args.eval_file, key,
                                    strict=previous["status"] == "complete")
            if verified["complete"]:
                return previous
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        server_dir = (args.results_root / "servers" / f"{key}-{stamp}-{os.getpid()}").resolve()
        server_dir.mkdir(parents=True, exist_ok=False)
        state = {"key": key, "repo_id": artifact["repo_id"], "revision": artifact["revision"],
                 "artifact_sha256": fingerprint, "eval_sha256": eval_hash,
                 "checkpoint_path": str(checkpoint), "status": "starting", "server_dir": str(server_dir),
                 "started_utc": utc_now(), "job_id": os.environ.get("SLURM_JOB_ID"),
                 "node": socket.gethostname(), "runtime_profile": artifact["launch"].get("runtime", "pinned")}
        atomic_json(server_dir / "download_receipt.json", receipt)
        atomic_json(server_dir / "artifact.json", artifact)
        atomic_json(status_path, state)
        environment = dict(os.environ)
        environment.update(artifact["launch"].get("env", {}))
        cache = tempfile.mkdtemp(prefix=f"additional-vllm-{os.environ.get('SLURM_JOB_ID', os.getpid())}-")
        environment.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1",
                           DO_NOT_TRACK="1", PYTHONUNBUFFERED="1", MAX_JOBS="6",
                           PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", VLLM_CACHE_ROOT=cache)
        server = sampler = None
        handles = []
        started = time.time()

        def remaining(default):
            if args.deadline_epoch:
                return min(default, max(0.01, args.deadline_epoch - time.time() - 120))
            return default

        try:
            runtime_code = ("import json,importlib.metadata as m;print(json.dumps({"
                            "'vllm_version':m.version('vllm'),'transformers_version':m.version('transformers')}))")
            text = run_logged([str(args.ctr_path), "python3", "-c", runtime_code],
                              server_dir / "runtime.log", environment, remaining(120))
            runtime = json.loads(text.strip().splitlines()[-1])
            state["runtime"] = runtime
            if state["runtime_profile"] == "pinned" and (
                    runtime.get("vllm_version") != "0.30.0" or runtime.get("transformers_version") != "5.17.0"):
                raise ValueError(f"pinned runtime mismatch: {runtime}")
            atomic_json(server_dir / "runtime.json", runtime)
            # Snapshot small native/HF configuration files for quantization and dtype provenance.
            for filename in ("config.json", "params.json", "hf_quant_config.json"):
                if (checkpoint / filename).is_file():
                    (server_dir / filename).write_bytes((checkpoint / filename).read_bytes())
            try:
                run_logged(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                           server_dir / "gpu.txt", environment, 15)
            except (OSError, ValueError):
                pass
            # Drop file-backed pages before every launch; never silently substitute 0.85 on failure.
            text = run_logged([str(args.ctr_path), "python3", "quant_qlora/nvfp4/dropcache.py", str(checkpoint)],
                              server_dir / "dropcache.log", environment, remaining(300))
            gpu_util = min(0.85, float(text.strip().splitlines()[-1]))
            if not math.isfinite(gpu_util) or not 0.1 <= gpu_util <= 0.85:
                raise ValueError("dropcache returned invalid GPU utilization")
            sampler_log = (server_dir / "sampler.log").open("w")
            handles.append(sampler_log)
            sampler = subprocess.Popen([str(args.ctr_path), "python3", "quant_qlora/quant_compare/mem_sampler.py",
                "--out", str(server_dir / "mem_samples.csv"), "--interval", "1"],
                cwd=ROOT, env=environment, stdout=sampler_log, stderr=subprocess.STDOUT, start_new_session=True)
            time.sleep(1)
            launch_time = time.time()
            for attempt in range(2):
                command = serve_command(artifact, checkpoint, args.ctr_path, args.port, gpu_util)
                atomic_json(server_dir / f"serve_command-{attempt + 1}.json", {"argv": command,
                            "environment": {k: environment[k] for k in artifact["launch"].get("env", {})}})
                (server_dir / "serve_args.txt").write_text("\n".join(command[3:]) + "\n")
                log_path = server_dir / ("vllm_server.log" if attempt == 0 else "vllm_server-retry.log")
                output = log_path.open("w")
                handles.append(output)
                server = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=output,
                                          stderr=subprocess.STDOUT, start_new_session=True)
                deadline = time.monotonic() + remaining(args.startup_timeout)
                ready = False
                while time.monotonic() < deadline:
                    if server.poll() is not None:
                        break
                    if healthcheck(f"http://127.0.0.1:{args.port}/health"):
                        ready = True
                        break
                    time.sleep(0.5)
                if ready:
                    break
                stop_process(server)
                server = None
                if attempt == 0 and "less than desired GPU memory utilization" in log_path.read_text(errors="replace"):
                    run_logged([str(args.ctr_path), "python3", "quant_qlora/nvfp4/dropcache.py", str(checkpoint)],
                               server_dir / "dropcache-retry.log", environment, remaining(300))
                    gpu_util = max(0.1, gpu_util - 0.04)
                    continue
                raise ValueError(f"server startup failed or timed out; see {log_path}")
            if not ready:
                raise ValueError("server startup failed after bounded memory retry")
            atomic_json(server_dir / "server.json", {"ckpt_key": key, "k": 0, "tools": 0,
                "model_path": str(checkpoint), "port": args.port,
                "base_url": f"http://127.0.0.1:{args.port}/v1", "job_id": state["job_id"],
                "node": state["node"], "t_launch": launch_time, "t_ready": time.time(),
                "ready": 1, "server_dir": str(server_dir)})
            for kind in ("smoke", "eval"):
                state["status"] = kind
                atomic_json(status_path, state)
                command = evaluator_command(args, artifact, server_dir, kind)
                atomic_json(server_dir / f"{kind}_command.json", {"argv": command})
                output = run_logged(command, server_dir / f"{kind}.log", environment,
                                    remaining(min(args.eval_timeout, 1200) if kind == "smoke" else args.eval_timeout),
                                    allow_nonzero=True)
                receipts = []
                for line in output.splitlines():
                    try:
                        candidate = json.loads(line)
                        if isinstance(candidate, dict) and candidate.get("run_dir"):
                            receipts.append(candidate)
                    except ValueError:
                        continue
                if not receipts:
                    raise ValueError(f"{kind} did not emit a run directory")
                run_dir = Path(receipts[-1]["run_dir"]).resolve()
                if not run_dir.is_relative_to(args.results_root.resolve()):
                    raise ValueError("evaluator output escapes new result root")
                verified = validate_run(run_dir, args.eval_file, key, kind=kind,
                                        limit=3 if kind == "smoke" else 0, strict=False)
                if not verified["complete"]:
                    raise ValueError(f"{kind} validation: {'; '.join(verified['errors'])}")
                run_meta = read_json(run_dir / "run_meta.json")
                run_meta.update(source_repo_id=artifact["repo_id"], source_revision=artifact["revision"],
                                source_download_receipt=str(server_dir / "download_receipt.json"),
                                launch_profile_notes=artifact["launch"].get("profile_notes"))
                atomic_json(run_dir / "run_meta.json", run_meta)
                state[f"{kind}_run_dir"] = str(run_dir)
                if kind == "eval":
                    state.update(run_dir=str(run_dir), verification=verified)
            state["status"] = "quality_issue" if state["verification"]["quality_errors"] else "complete"
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            state.update(status="failed", error=str(error))
        except BaseException as error:
            state.update(status="interrupted", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            stop_process(server)
            stop_process(sampler)
            for handle in handles:
                handle.close()
            try:
                run_logged([str(args.ctr_path), "python3", "-m", "sweep.serverstats", str(server_dir)],
                           server_dir / "serverstats.log", environment, 60)
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            # Only remove the unique cache directory this worker created.
            import shutil
            shutil.rmtree(cache, ignore_errors=True)
            state.update(finished_utc=utc_now(), wall_s=round(time.time() - started, 3))
            atomic_json(status_path, state)
        return state


def aggregate(args) -> dict:
    entries = read_json(args.manifest)["artifacts"]
    states, rows = {}, []
    for entry in entries:
        key = entry["key"]
        try:
            state = read_json(args.results_root / "workers" / f"{key}.json")
        except (OSError, ValueError):
            state = {"status": "pending"}
        if state.get("status") in {"complete", "quality_issue"}:
            verification = validate_run(Path(state.get("run_dir", "")), args.eval_file, key, strict=False)
            fingerprint = hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()
            if (state.get("artifact_sha256") != fingerprint or state.get("revision") != entry["revision"]
                    or state.get("eval_sha256") != hashlib.sha256(args.eval_file.read_bytes()).hexdigest()):
                verification = {"complete": False, "errors": ["worker artifact/revision/evaluation provenance mismatch"]}
            if not verification["complete"]:
                state = {**state, "status": "invalid", "verification": verification}
            else:
                rows.append({"key": key, "repo_id": entry["repo_id"], "revision": entry["revision"],
                             "status": state["status"], "quality_errors": verification.get("quality_errors", 0),
                             "score": verification.get("score"), "p90_total_s": verification.get("p90_total_s"),
                             "run_dir": state["run_dir"]})
        states[key] = state
    result = {"complete": bool(states) and all(state.get("status") in {"complete", "quality_issue"}
                                              for state in states.values()),
              "updated_utc": utc_now(), "n_artifacts": len(entries), "n_measured": len(rows),
              "n_complete": sum(state.get("status") == "complete" for state in states.values()),
              "n_quality_issue": sum(state.get("status") == "quality_issue" for state in states.values()), "states": states}
    atomic_json(args.results_root / "completion.json", result)
    with (args.results_root / "scores.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=["key", "repo_id", "revision", "status", "quality_errors",
                                                   "score", "p90_total_s", "run_dir"])
        writer.writeheader()
        writer.writerows(rows)
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--key")
    selection.add_argument("--keys", nargs="+")
    selection.add_argument("--aggregate", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-root", type=Path)
    parser.add_argument("--receipt-root", type=Path)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--eval-file", type=Path, default=ROOT / "evals/ece2k7.jsonl")
    parser.add_argument("--ctr-path", type=Path, default=ROOT / "ctr")
    parser.add_argument("--startup-timeout", type=float, default=1800)
    parser.add_argument("--eval-timeout", type=float, default=10800)
    parser.add_argument("--port", type=int, default=20000 + int(os.environ.get("SLURM_JOB_ID", os.getpid())) % 20000)
    parser.add_argument("--deadline-epoch", type=float, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if "ece2k7-20261018" in args.results_root.resolve().parts:
        parser.error("the original completed run is immutable; choose a new results root")
    if args.checkpoint and not args.key:
        parser.error("--checkpoint requires one --key")
    if not args.aggregate and not (args.checkpoint or args.checkpoint_root):
        parser.error("provide --checkpoint or --checkpoint-root")
    if (not all(math.isfinite(value) for value in (args.startup_timeout, args.eval_timeout, args.deadline_epoch))
            or args.startup_timeout <= 0 or args.eval_timeout <= 0 or args.deadline_epoch < 0
            or not 0 < args.port < 65536):
        parser.error("invalid startup timeout, eval timeout, or port")
    args.ctr_path = args.ctr_path.resolve()
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.aggregate:
        result = aggregate(args)
        print(json.dumps(result))
        return 0 if result["complete"] else 1
    if args.dry_run:
        for key in args.keys or [args.key]:
            artifact = load_artifact(args.manifest, key)
            checkpoint = args.checkpoint or args.checkpoint_root / key
            print(json.dumps({"key": key, "serve_command": serve_command(
                artifact, checkpoint, args.ctr_path, args.port)}))
        return 0
    failures = []
    for key in args.keys or [args.key]:
        try:
            state = execute_one(args, load_artifact(args.manifest, key))
        except (OSError, ValueError) as error:
            state = {"key": key, "status": "failed", "error": str(error), "finished_utc": utc_now()}
            atomic_json(args.results_root / "workers" / f"{key}.json", state)
        print(json.dumps(state), flush=True)
        if state["status"] not in {"complete", "quality_issue"}:
            failures.append(key)
    return int(bool(failures))


if __name__ == "__main__":
    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupt)
    try:
        sys.exit(main())
    except (OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        sys.exit(2)
