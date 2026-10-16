"""Run controls that keep calibration, gates, and failed runs honest."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from sweep import run_eval
from sweep.registry import resolve


def args(tmp_path, *extra):
    return run_eval.parse_args([
        "--base-url", "http://localhost:8000/v1", "--ckpt", "ornith9b-bf16-base",
        "--k", "0", "--budgets", str(tmp_path / "budgets.json"), *extra,
    ])


def test_gate_kind_runs_all_levels_without_calibrating(tmp_path):
    a = args(tmp_path, "--kinds", "gate")
    assert a.kinds == ["gate"]
    assert run_eval.KIND_LIMIT["gate"] == 30


@pytest.mark.parametrize("extra", [
    ["--concurrency", "0"], ["--limit", "-1"], ["--cap", "-1"],
    ["--k", "4"], ["--levels", ""], ["--kinds", ""],
    ["--option", "cap8k", "--ckpt", "swift27b-bf16-base"],
])
def test_invalid_run_controls_rejected_before_connecting(tmp_path, extra):
    with pytest.raises(SystemExit):
        args(tmp_path, *extra)


@pytest.mark.parametrize("rows", [[], [
    {"id": "q", "messages": [{"role": "user", "content": "a"}]},
    {"id": "q", "messages": [{"role": "user", "content": "b"}]},
]])
def test_eval_questions_require_nonempty_unique_ids(tmp_path, rows):
    p = tmp_path / "questions.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError):
        run_eval.load_items(p)


def test_budgets_remain_fixed_after_the_first_untuned_pilot(tmp_path):
    p = tmp_path / "budgets.json"
    original = {"ornith9b": {"p25": 100, "median": 200, "source_run": "first"}}
    p.write_text(json.dumps(original))
    rd = tmp_path / "pilot"
    rd.mkdir()
    (rd / "records.jsonl").write_text("".join(json.dumps({
        "question_id": str(i), "error": "", "reasoning_tokens": 900, "hit_cap": False,
    }) + "\n" for i in range(5)))
    (rd / "run_meta.json").write_text(json.dumps({"complete": True, "n_errors": 0}))
    runner = run_eval.Runner.__new__(run_eval.Runner)
    runner.a = args(tmp_path)
    runner.ck = resolve("ornith9b-bf16-base")
    runner.model = "ornith9b"
    runner.write_budgets(rd)
    assert json.loads(p.read_text()) == original


def test_completion_limit_refuses_prompt_that_leaves_no_answer_space():
    with pytest.raises(ValueError, match="context"):
        run_eval.completion_limit(prompt_length=16380, model_length=16384, wanted=6144)


def test_completion_limit_respects_prompt_and_model_window():
    assert run_eval.completion_limit(prompt_length=15000, model_length=16384, wanted=6144) == 1368


def test_missing_reasoning_budget_is_a_failed_run(tmp_path, monkeypatch):
    runner = run_eval.Runner.__new__(run_eval.Runner)
    runner.a = args(tmp_path, "--levels", "low")
    runner.ck = resolve("ornith9b-bf16-base")
    runner.model = "ornith9b"
    monkeypatch.setattr(run_eval, "Runner", lambda a: runner)
    assert asyncio.run(run_eval.amain(runner.a)) == 1


def test_server_metadata_prevents_mislabelling_checkpoint_depth(tmp_path):
    server_dir = tmp_path / "server"
    server_dir.mkdir()
    (server_dir / "server.json").write_text(json.dumps({"ckpt_key": "ornith9b-bf16-base", "k": 1}))
    with pytest.raises(SystemExit):
        args(tmp_path, "--server-dir", str(server_dir))


def test_judge_endpoint_is_required_with_judge_model(tmp_path):
    with pytest.raises(SystemExit):
        args(tmp_path, "--judge", "external-judge")
