"""Completion and launch isolation regressions for additional model jobs."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_cli_can_describe_launch_without_starting_a_server(tmp_path):
    """A missing worker or accidental live launch breaks the review-only command."""
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    manifest = tmp_path / "models.json"
    manifest.write_text(json.dumps({"schema_version": 1, "artifacts": [{
        "key": "sample", "repo_id": "publisher/model", "revision": "a" * 40,
        "launch": {"family": "plain", "mode": "native", "parser": "none",
                   "flags": [], "env": {}}}]}))
    result = subprocess.run([sys.executable, "-m", "sweep.additional_sweep",
                             "--manifest", str(manifest), "--key", "sample",
                             "--checkpoint", str(checkpoint), "--dry-run"],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    command = data["serve_command"]
    assert str(checkpoint) in command
    assert command[command.index("--kv-cache-memory-bytes") + 1] == "32G"
    assert command[command.index("--max-model-len") + 1] == "16384"
    assert "--enforce-eager" in command
    assert "--no-enable-prefix-caching" in command
    assert "--speculative-config" not in command


def fixture_run(tmp_path, *, count=72):
    eval_file = tmp_path / "eval.jsonl"
    eval_file.write_text("".join(json.dumps({"id": f"q{i}"}) + "\n" for i in range(72)))
    run = tmp_path / "run"
    run.mkdir()
    rows = [{"question_id": f"q{i}", "seed": 0, "kind": "eval", "error": None,
             "finish_reason": "stop", "answer_text": "Final answer: 1", "total_s": 1.0} for i in range(count)]
    (run / "records.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (run / "grades.jsonl").write_text("".join(json.dumps({"question_id": row["question_id"],
                                                            "score": 1}) + "\n" for row in rows))
    (run / "run_meta.json").write_text(json.dumps({"complete": True, "n_done": count,
        "n_errors": 0, "ckpt_key": "sample", "kind": "eval", "seeds": [0],
        "eval_sha256": hashlib.sha256(eval_file.read_bytes()).hexdigest()}))
    (run / "summary.json").write_text(json.dumps({"eval_score": 1, "p90_total_s": 1,
                                                 "grade_error": None}))
    return run, eval_file


def test_completion_requires_all_unique_records_and_grades(tmp_path):
    """A lying complete marker must not hide a missing question."""
    from sweep.additional_sweep import validate_run
    run, eval_file = fixture_run(tmp_path, count=71)
    verification = validate_run(run, eval_file, "sample")
    assert verification["complete"] is False
    assert any("coverage" in error for error in verification["errors"])


def test_complete_marker_does_not_hide_capped_or_empty_answers(tmp_path):
    from sweep.additional_sweep import validate_run
    run, eval_file = fixture_run(tmp_path)
    records = [json.loads(line) for line in (run / "records.jsonl").read_text().splitlines()]
    records[0]["finish_reason"] = "length"
    records[1]["answer_text"] = ""
    (run / "records.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    assert validate_run(run, eval_file, "sample")["complete"] is False


def test_complete_run_accepts_low_scores_as_real_measurements(tmp_path):
    from sweep.additional_sweep import validate_run
    run, eval_file = fixture_run(tmp_path)
    (run / "grades.jsonl").write_text("".join(json.dumps({"question_id": f"q{i}", "score": 0})
                                                + "\n" for i in range(72)))
    (run / "summary.json").write_text(json.dumps({"eval_score": 0, "p90_total_s": 1, "grade_error": None}))
    assert validate_run(run, eval_file, "sample")["complete"] is True


def test_duplicate_questions_do_not_count_as_full_coverage(tmp_path):
    from sweep.additional_sweep import validate_run
    run, eval_file = fixture_run(tmp_path)
    rows = (run / "records.jsonl").read_text().splitlines()
    rows[-1] = rows[0]
    (run / "records.jsonl").write_text("\n".join(rows) + "\n")
    assert validate_run(run, eval_file, "sample")["complete"] is False


def test_manifest_cannot_override_fixed_memory_or_speculation_protocol(tmp_path):
    import pytest
    from sweep.additional_sweep import load_artifact
    manifest = tmp_path / "models.json"
    for flags in (["--kv-cache-memory-bytes", "8G"], ["--max-model-len=8192"],
                  ["--speculative-config", "{}"], ["--enable-prefix-caching"]):
        manifest.write_text(json.dumps({"schema_version": 1, "artifacts": [{
            "key": "sample", "repo_id": "publisher/model", "revision": "a" * 40,
            "launch": {"family": "plain", "mode": "native", "parser": "none",
                       "flags": flags, "env": {}}}]}))
        with pytest.raises(ValueError, match="fixed"):
            load_artifact(manifest, "sample")


def test_receipt_must_match_immutable_snapshot_and_revision(tmp_path):
    import pytest
    from sweep.additional_sweep import verify_receipt
    checkpoint = tmp_path / "snapshot"
    checkpoint.mkdir()
    artifact = {"key": "sample", "repo_id": "publisher/model", "revision": "a" * 40}
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({**artifact, "revision": "b" * 40,
                                  "snapshot_path": str(checkpoint), "complete": True}))
    with pytest.raises(ValueError, match="revision"):
        verify_receipt(artifact, checkpoint, receipt)


def prepared_worker(tmp_path, *, bad_full=False, bad_smoke=False, startup_failure=False, quality_issue=False):
    """Only GPU/HTTP operations are external doubles; persistence and validation are real."""
    from sweep.additional_sweep import parse_args
    checkpoint = tmp_path / "snapshots" / ("a" * 40)
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.json").write_text("{}")
    (checkpoint / "model.safetensors").write_text("fixture, not model weights")
    _, eval_file = fixture_run(tmp_path)
    artifact = {"key": "sample", "repo_id": "publisher/model", "revision": "a" * 40,
                "format": "bf16", "launch": {"family": "plain", "mode": "native",
                "parser": "none", "flags": [], "env": {}}}
    manifest = tmp_path / "models.json"
    manifest.write_text(json.dumps({"schema_version": 1, "artifacts": [artifact]}))
    receipt_dir = tmp_path / "receipts"
    receipt_dir.mkdir()
    (receipt_dir / "sample.json").write_text(json.dumps({**artifact,
        "snapshot_path": str(checkpoint), "complete": True}))
    script = tmp_path / "fake_ctr"
    script.write_text("#!" + sys.executable + "\n" + r'''
import hashlib,json,os,pathlib,sys,time
args=sys.argv[1:]
if os.environ.get('PYTHON3_ONLY')=='1' and args[0]=='python':
    print('python: executable file not found',file=sys.stderr);sys.exit(255)
if args[0]=='vllm':
    if os.environ.get('BAD_STARTUP')=='1':
        print('Unsupported GPU kernel',flush=True);sys.exit(3)
    print('Using fixture FP4 kernel',flush=True)
    while True: time.sleep(.1)
if '-c' in args:
    print(json.dumps({'vllm_version':'0.30.0','transformers_version':'5.17.0'}));sys.exit(0)
if any('dropcache.py' in x for x in args): print('0.85');sys.exit(0)
if any('mem_sampler.py' in x for x in args):
    while True: time.sleep(.1)
if 'sweep.serverstats' in args: sys.exit(0)
assert 'sweep.additional_eval' in args, args
def option(name,default=None):return args[args.index(name)+1] if name in args else default
kind=option('--kind','eval');eval_file=pathlib.Path(option('--eval-file'))
items=[json.loads(x) for x in eval_file.read_text().splitlines()]
if option('--limit'):items=items[:int(option('--limit'))]
if kind=='smoke' and os.environ.get('BAD_SMOKE')=='1':sys.exit(7)
out=pathlib.Path(option('--out-root'))/'runs'/'sample.native.mtp0'/(kind+'-fixture')
out.mkdir(parents=True)
count=len(items)
if kind=='eval' and os.environ.get('BAD_FULL')=='1':items=items[:-1]
rows=[{'question_id':x['id'],'seed':0,'kind':kind,'error':None,'finish_reason':'stop','answer_text':'1','total_s':1.0} for x in items]
quality=os.environ.get('QUALITY_ISSUE')=='1'
if quality:rows[0].update(error='nonterminal_answer: length',finish_reason='length')
(out/'records.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
(out/'grades.jsonl').write_text(''.join(json.dumps({'question_id':x['id'],'score':0 if quality and i==0 else 1})+'\n' for i,x in enumerate(items)))
(out/'run_meta.json').write_text(json.dumps({'complete':True,'n_done':count,'n_errors':int(quality),'ckpt_key':'sample','kind':kind,'eval_sha256':hashlib.sha256(eval_file.read_bytes()).hexdigest()}))
(out/'summary.json').write_text(json.dumps({'eval_score':(count-1)/count if quality else 1,'p90_total_s':1,'grade_error':None}))
print(json.dumps({'run_dir':str(out),'complete':True,'n_errors':int(quality),'score':1,'p90_total_s':1,'grade_error':None}))
sys.exit(int(quality))
''')
    script.chmod(0o755)
    artifact["launch"]["env"].update(BAD_FULL=str(int(bad_full)), BAD_SMOKE=str(int(bad_smoke)),
                                       BAD_STARTUP=str(int(startup_failure)), QUALITY_ISSUE=str(int(quality_issue)))
    manifest.write_text(json.dumps({"schema_version": 1, "artifacts": [artifact]}))
    args = parse_args(["--manifest", str(manifest), "--key", "sample", "--checkpoint", str(checkpoint),
                       "--receipt-root", str(receipt_dir), "--results-root", str(tmp_path / "results"),
                       "--eval-file", str(eval_file), "--ctr-path", str(script),
                       "--startup-timeout", "2", "--eval-timeout", "4"])
    return args, artifact


def test_worker_runs_smoke_full_and_resumes_without_relaunch(tmp_path):
    from sweep.additional_sweep import execute_one
    args, artifact = prepared_worker(tmp_path)
    first = execute_one(args, artifact, healthcheck=lambda url: True)
    assert first["status"] == "complete"
    assert first["verification"]["n_records"] == 72
    second = execute_one(args, artifact, healthcheck=lambda url: False)
    assert second["status"] == "complete"
    assert second["server_dir"] == first["server_dir"]
    assert len(list((args.results_root / "servers").iterdir())) == 1


def test_worker_supports_runtime_with_only_python3(tmp_path):
    """The existing nightly image has python3 without a python command alias."""
    from sweep.additional_sweep import execute_one
    args, artifact = prepared_worker(tmp_path)
    artifact["launch"]["env"]["PYTHON3_ONLY"] = "1"
    state = execute_one(args, artifact, healthcheck=lambda url: True)
    assert state["status"] == "complete", state.get("error")
    assert state["verification"]["n_records"] == 72


def test_worker_rejects_evaluator_success_with_missing_records(tmp_path):
    from sweep.additional_sweep import execute_one
    args, artifact = prepared_worker(tmp_path, bad_full=True)
    state = execute_one(args, artifact, healthcheck=lambda url: True)
    assert state["status"] == "failed"
    assert "coverage" in state["error"]
    assert (Path(state["server_dir"]) / "eval.log").is_file()


def test_worker_never_runs_full_eval_after_failed_smoke(tmp_path):
    from sweep.additional_sweep import execute_one
    args, artifact = prepared_worker(tmp_path, bad_smoke=True)
    state = execute_one(args, artifact, healthcheck=lambda url: True)
    assert state["status"] == "failed"
    assert not list(args.results_root.glob("runs/*/eval-*"))


def test_server_start_failure_is_terminal_and_does_not_claim_eval(tmp_path):
    from sweep.additional_sweep import execute_one
    args, artifact = prepared_worker(tmp_path, startup_failure=True)
    state = execute_one(args, artifact, healthcheck=lambda url: False)
    assert state["status"] == "failed"
    assert not list(args.results_root.glob("runs/*/eval-*"))
    assert "startup" in state["error"]


def test_aggregation_revalidates_claimed_complete_worker(tmp_path):
    from sweep.additional_sweep import aggregate
    args, artifact = prepared_worker(tmp_path)
    run = tmp_path / "run"
    # A worker left a complete marker for a full run whose last answer later vanished.
    rows = (run / "records.jsonl").read_text().splitlines()
    (run / "records.jsonl").write_text("\n".join(rows[:-1]) + "\n")
    worker_dir = args.results_root / "workers"
    worker_dir.mkdir(parents=True)
    (worker_dir / "sample.json").write_text(json.dumps({"status": "complete", "run_dir": str(run)}))
    result = aggregate(args)
    assert result["complete"] is False
    assert result["states"]["sample"]["status"] == "invalid"


def test_full_coverage_with_capped_answer_keeps_measured_score(tmp_path):
    """One poor answer must not erase the other 71 measurements or stop at the smoke stage."""
    from sweep.additional_sweep import execute_one, aggregate
    args, artifact = prepared_worker(tmp_path, quality_issue=True)
    state = execute_one(args, artifact, healthcheck=lambda url: True)
    assert state["status"] == "quality_issue"
    assert state["verification"]["n_records"] == 72
    result = aggregate(args)
    assert result["n_measured"] == 1
    assert "0.986111" in (args.results_root / "scores.csv").read_text()


def test_evaluator_uses_actual_snapshot_for_quantization_provenance(tmp_path):
    from sweep.additional_sweep import evaluator_command
    args, artifact = prepared_worker(tmp_path)
    command = evaluator_command(args, artifact, tmp_path / "server", "eval")
    assert command[command.index("--model") + 1] == str(args.checkpoint.resolve())


def test_aggregation_refuses_completed_rows_from_another_revision(tmp_path):
    from sweep.additional_sweep import execute_one, aggregate
    args, artifact = prepared_worker(tmp_path)
    assert execute_one(args, artifact, healthcheck=lambda url: True)["status"] == "complete"
    data = json.loads(args.manifest.read_text())
    data["artifacts"][0]["revision"] = "b" * 40
    args.manifest.write_text(json.dumps(data))
    result = aggregate(args)
    assert result["complete"] is False
    assert result["n_measured"] == 0


def test_worker_rejects_overwriting_original_completed_run(tmp_path):
    import pytest
    from sweep.additional_sweep import parse_args
    with pytest.raises(SystemExit):
        parse_args(["--manifest", "models.json", "--key", "sample", "--checkpoint", str(tmp_path),
                    "--results-root", str(tmp_path / "ece2k7-20261018")])


def test_sbatch_forwards_keys_and_slurm_deadline(tmp_path):
    import os
    fake = tmp_path / "python3"
    fake.write_text("#!" + sys.executable + "\nimport json,sys;print(json.dumps(sys.argv[1:]))\n")
    fake.chmod(0o755)
    result = subprocess.run(["bash", str(ROOT / "sweep/additional.sbatch"), "--manifest", "models.json",
                             "--keys", "first", "second", "--checkpoint-root", "/checkpoints"],
                            env={**os.environ, "PATH": str(tmp_path) + ":" + os.environ["PATH"],
                                 "SWEEP_ROOT": str(tmp_path), "SLURM_JOB_END_TIME": "2000000000"},
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    command = json.loads(result.stdout)
    assert command[:2] == ["-m", "sweep.additional_sweep"]
    assert command[command.index("--keys") + 1:command.index("--keys") + 3] == ["first", "second"]
    assert command[command.index("--deadline-epoch") + 1] == "2000000000"


def test_sbatch_runs_from_the_submitted_isolated_source(tmp_path):
    """Slurm's --chdir must not be undone by a hard-coded original repository path."""
    import os
    fake = tmp_path / "python3"
    fake.write_text("#!" + sys.executable + "\nimport os;print(os.getcwd())\n")
    fake.chmod(0o755)
    environment = {**os.environ, "PATH": str(tmp_path) + ":" + os.environ["PATH"],
                   "SLURM_SUBMIT_DIR": str(tmp_path)}
    environment.pop("SWEEP_ROOT", None)
    result = subprocess.run(["bash", str(ROOT / "sweep/additional.sbatch"),
                             "--manifest", "models.json", "--key", "sample"],
                            env=environment, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert Path(result.stdout.strip()).resolve() == tmp_path.resolve()


def test_completion_recomputes_score_from_grades_instead_of_trusting_summary(tmp_path):
    from sweep.additional_sweep import validate_run
    run, eval_file = fixture_run(tmp_path)
    (run / "grades.jsonl").write_text("".join(json.dumps({"question_id": f"q{i}", "score": 0})
                                                + "\n" for i in range(72)))
    checked = validate_run(run, eval_file, "sample")
    assert checked["complete"] is False
    assert any("score" in error for error in checked["errors"])


def test_completion_recomputes_latency_and_rejects_invalid_measurements(tmp_path):
    from sweep.additional_sweep import validate_run
    run, eval_file = fixture_run(tmp_path)
    for bad_value in (20, None, float("nan")):
        rows = [json.loads(line) for line in (run / "records.jsonl").read_text().splitlines()]
        for row in rows:
            row["total_s"] = bad_value
        (run / "records.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        assert validate_run(run, eval_file, "sample")["complete"] is False
