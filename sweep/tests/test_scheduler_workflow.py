"""Exercise queue guards and staged submission using real shell/process boundaries."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap

import pytest

from sweep import pipeline, registry


@pytest.fixture
def scheduler(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    scripts = root / "sweep"
    scripts.mkdir(parents=True)
    shutil.copyfile(Path(pipeline.__file__).with_name("submit.sh"), scripts / "submit.sh")
    bindir = tmp_path / "scheduler-bin"
    bindir.mkdir()
    programs = {
        "squeue": """
            import os, sys
            if os.environ.get('QUEUE_ERROR'):
                print('scheduler unavailable', file=sys.stderr)
                raise SystemExit(7)
            names = os.environ.get('QUEUED_JOBS', '').splitlines()
            for i, name in enumerate(names):
                print(name if '-o' in sys.argv else f'{i + 100} {name} RUNNING')
        """,
        "sbatch": """
            import json, os, pathlib, sys
            path = pathlib.Path(os.environ['SUBMISSIONS'])
            before = path.read_text().splitlines() if path.exists() else []
            with path.open('a') as f:
                f.write(json.dumps({'args': sys.argv[1:], 'env': {
                    k: os.environ.get(k) for k in (
                        'BUDGETS', 'RESULTS_ROOT', 'STRESS', 'CONC',
                        'JUDGE', 'JUDGE_BASE_URL', 'LATENCY_TARGET',
                    )}}) + '\\n')
            if len(before) + 1 == int(os.environ.get('FAIL_SUBMISSION', '0')):
                print('allocation failed', file=sys.stderr)
                raise SystemExit(9)
            print(1234 + len(before))
        """,
    }
    for name, source in programs.items():
        script = bindir / name
        script.write_text(f"#!{sys.executable}\n" + textwrap.dedent(source))
        script.chmod(0o755)
    log = tmp_path / "submissions.jsonl"
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("SUBMISSIONS", str(log))
    monkeypatch.setenv("QUEUED_JOBS", "")
    monkeypatch.setenv("SWEEP_JOB_PREFIX", "ev-")
    monkeypatch.delenv("QUEUE_ERROR", raising=False)
    monkeypatch.delenv("FAIL_SUBMISSION", raising=False)
    monkeypatch.chdir(root)
    return root, log


def submissions(log):
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


@pytest.mark.parametrize(("jobs", "prefix", "allowed"), [
    ([], "ev-", True),
    (["ql-train", "q4-quant", "p0-probe"], "ev-", True),
    (["ql-train", "q4-quant", "p0-probe", "mcp-probe"], "ev-", False),
    (["ev-other"], "ev-", False),
    (["ev-other"], "st-", True),
    (["st-other"], "st-", False),
])
def test_queue_guard_enforces_total_and_feature_limits(scheduler, monkeypatch, jobs, prefix, allowed):
    root, log = scheduler
    monkeypatch.setenv("QUEUED_JOBS", "\n".join(jobs))
    monkeypatch.setenv("SWEEP_JOB_PREFIX", prefix)
    command = ["bash", "sweep/submit.sh", "--wait", "-J", prefix + "test", "job with spaces.sbatch"]
    result = subprocess.run(command, capture_output=True, text=True)
    assert (result.returncode == 0) is allowed, result.stderr
    assert len(submissions(log)) == int(allowed)
    if allowed:
        assert submissions(log)[0]["args"] == ["--wait", "-J", prefix + "test", "job with spaces.sbatch"]


def test_queue_outage_cannot_be_interpreted_as_an_empty_queue(scheduler, monkeypatch):
    _, log = scheduler
    monkeypatch.setenv("QUEUE_ERROR", "1")
    result = subprocess.run(["bash", "sweep/submit.sh", "job.sbatch"], capture_output=True, text=True)
    assert result.returncode != 0
    assert "scheduler unavailable" in result.stderr
    assert submissions(log) == []


def prepare_pipeline(root, monkeypatch, *, missing_second=False):
    ckpt_root = root / "checkpoints"
    monkeypatch.setattr(registry, "CKPT_ROOT", ckpt_root)
    keys = ["ornith9b-bf16-base", "ornith9b-nvfp4-base"]
    for key in keys[:1] if missing_second else keys:
        directory = ckpt_root / key
        directory.mkdir(parents=True)
        (directory / "sweep_meta.json").write_text(json.dumps({"key": key}))
        # Inventory checks presence; no model is loaded or submitted to a real GPU.
        (directory / "model.safetensors").touch()
    questions = root / "course questions.jsonl"
    questions.write_text(json.dumps({"id": "q1", "messages": [{"role": "user", "content": "2 + 2?"}]}) + "\n")
    budgets = root / "fixed budgets.json"
    budgets.write_text(json.dumps({"ornith9b": {"p25": 100, "median": 200}}))
    args = [
        "gate", "--ckpt", keys[0], "--ckpt", keys[1],
        "--eval-file", str(questions), "--budgets", str(budgets),
        "--results-root", str(root / "results"), "--latency-target", "45",
    ]
    return args


def test_preview_has_no_scheduler_side_effects_even_when_queue_is_unavailable(scheduler, monkeypatch, capsys):
    root, log = scheduler
    args = prepare_pipeline(root, monkeypatch)
    monkeypatch.setenv("QUEUE_ERROR", "1")
    assert pipeline.main(args) == 0
    manifest = json.loads(capsys.readouterr().out)
    assert len(manifest["launches"]) == 2
    assert all(not entry["blocked"] for entry in manifest["launches"])
    assert submissions(log) == []


def test_execute_preserves_inputs_through_pipeline_queue_guard_and_scheduler(scheduler, monkeypatch):
    root, log = scheduler
    args = prepare_pipeline(root, monkeypatch)
    assert pipeline.main([*args, "--execute"]) == 0
    calls = submissions(log)
    assert len(calls) == 2
    assert [entry["args"][-5:] for entry in calls] == [
        ["ornith9b-bf16-base", "1", "gate", "off,low,medium,high", str(root / "course questions.jsonl")],
        ["ornith9b-nvfp4-base", "1", "gate", "off,low,medium,high", str(root / "course questions.jsonl")],
    ]
    assert all(entry["env"]["BUDGETS"] == str(root / "fixed budgets.json") for entry in calls)
    assert all(entry["env"]["RESULTS_ROOT"] == str(root / "results") for entry in calls)
    assert all(entry["env"]["STRESS"] == "0" and entry["env"]["CONC"] == "8" for entry in calls)
    assert all(entry["env"]["LATENCY_TARGET"] == "45.0" for entry in calls)
    assert all(entry["args"][:3] == ["--wait", "--time", "03:00:00"] for entry in calls)


def test_blocked_later_checkpoint_prevents_every_submission(scheduler, monkeypatch):
    root, log = scheduler
    args = prepare_pipeline(root, monkeypatch, missing_second=True)
    with pytest.raises(SystemExit) as error:
        pipeline.main([*args, "--execute"])
    assert error.value.code == 1
    assert submissions(log) == []


def test_failed_job_stops_pipeline_before_next_submission(scheduler, monkeypatch):
    root, log = scheduler
    args = prepare_pipeline(root, monkeypatch)
    monkeypatch.setenv("FAIL_SUBMISSION", "1")
    with pytest.raises(SystemExit) as error:
        pipeline.main([*args, "--execute"])
    assert error.value.code == 1
    calls = submissions(log)
    assert len(calls) == 1
    assert "ornith9b-bf16-base" in calls[0]["args"]
