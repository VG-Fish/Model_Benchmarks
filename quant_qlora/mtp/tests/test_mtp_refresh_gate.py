"""MTP refresh needs a valid paired depth-one acceptance measurement."""
import importlib
import json

import pytest


@pytest.fixture()
def gate():
    try:
        module = importlib.import_module("quant_qlora.mtp.gate")
    except ModuleNotFoundError:
        module = None
    assert module is not None, "conditional MTP acceptance gate is not implemented"
    return module


def run_dir(tmp_path, name, *, accepted=800, drafts=1000, **meta_changes):
    directory = tmp_path / name
    directory.mkdir()
    checkpoint = "ornith9b-bf16-base" if name == "base" else "ornith9b-bf16-qlora"
    meta = dict(config_id=f"{checkpoint}.high.mtp1", ckpt_key=checkpoint, level="high", k=1,
                complete=True, sampling="greedy", n_samples=1, concurrency=8,
                eval_sha256_16="same-eval-hash", kind="mtpcheck", n_requests=50, n_done=50,
                request_extras={"thinking_token_budget": 4096},
                spec_decode_delta={"spec_decode_num_drafts": drafts,
                                   "spec_decode_num_draft_tokens": drafts,
                                   "spec_decode_num_accepted_tokens": accepted})
    meta.update(meta_changes)
    (directory / "run_meta.json").write_text(json.dumps(meta))
    (directory / "records.jsonl").write_text("".join(json.dumps(dict(
        question_id=f"q{i}", seed=0, n_samples=1, error="", finish_reason="stop", temperature=0,
    )) + "\n" for i in range(50)))
    return directory


@pytest.mark.parametrize(("tuned_accepted", "decision", "needed"), [
    (778, "keep_head", False), (700, "keep_head", False), (699, "refresh_required", True),
])
def test_refresh_requires_strictly_more_than_ten_percentage_points(gate, tmp_path, tuned_accepted, decision, needed):
    base = run_dir(tmp_path, "base")
    tuned = run_dir(tmp_path, "tuned", accepted=tuned_accepted)
    result = gate.compare_runs(tuned, base)
    assert result["eligible"] and result["decision"] == decision
    assert result["refresh_required"] is needed
    assert result["base"]["acceptance_rate"] == 0.8


@pytest.mark.parametrize("changes", [
    {"complete": False}, {"k": 2}, {"concurrency": 1}, {"sampling": "card"},
    {"eval_sha256_16": "other-eval"}, {"spec_decode_delta": {}},
    {"request_extras": {"thinking_token_budget": 8192}},
])
def test_incomplete_or_incompatible_evidence_cannot_authorize_refresh(gate, tmp_path, changes):
    base = run_dir(tmp_path, "base")
    tuned = run_dir(tmp_path, "tuned", accepted=400, **changes)
    result = gate.compare_runs(tuned, base)
    assert not result["eligible"] and result["refresh_required"] is None
    assert result["decision"] == "insufficient_evidence" and result["blockers"]


@pytest.mark.parametrize("change", [{"error": "timeout"}, {"finish_reason": "length"},
                                    {"question_id": "different-question"}, {"seed": 1}])
def test_question_pairing_and_natural_ends_are_required(gate, tmp_path, change):
    base = run_dir(tmp_path, "base")
    tuned = run_dir(tmp_path, "tuned", accepted=400)
    path = tuned / "records.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    records[0].update(change)
    path.write_text("".join(json.dumps(row) + "\n" for row in records))
    result = gate.compare_runs(tuned, base)
    assert not result["eligible"] and result["refresh_required"] is None


def test_legacy_smoke_acceptance_is_diagnostic_and_never_triggers_training(gate, tmp_path):
    paths = []
    for name, accepted, drafts in (("base", 1693, 2119), ("tuned", 1475, 1896)):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps({"spec": {"counters_delta": {
            "vllm:spec_decode_num_drafts": drafts, "vllm:spec_decode_num_draft_tokens": drafts,
            "vllm:spec_decode_num_accepted_tokens": accepted}},
            "results": [{"question": "An RC filter question", "finish_reason": "length"}]}))
        paths.append(path)
    result = gate.compare_runs(paths[1], paths[0])
    assert result["observed_drop_pp"] == pytest.approx(2.1, abs=0.01)
    assert not result["eligible"] and result["refresh_required"] is None
    assert any("legacy" in blocker for blocker in result["blockers"])


def test_cli_writes_reviewable_gate_report_and_returns_trigger_status(gate, tmp_path):
    base = run_dir(tmp_path, "base")
    tuned = run_dir(tmp_path, "tuned", accepted=650)
    out = tmp_path / "report.json"
    assert gate.main([str(tuned), str(base), "--out", str(out)]) == 1
    report = json.loads(out.read_text())
    assert report["decision"] == "refresh_required" and report["observed_drop_pp"] == 15.0
    assert report["training_implemented"] is False


def four_levels(tmp_path):
    tuned, base = {}, {}
    for level in ("off", "low", "medium", "high"):
        parent = tmp_path / level
        parent.mkdir()
        tuned[level] = run_dir(parent, "tuned", accepted=778,
                               level=level, config_id=f"ornith9b-bf16-qlora.{level}.mtp1")
        base[level] = run_dir(parent, "base", level=level, config_id=f"ornith9b-bf16-base.{level}.mtp1")
    return tuned, base


def test_model_gate_keeps_head_only_when_all_four_levels_are_eligible(gate, tmp_path):
    tuned, base = four_levels(tmp_path)
    report = gate.compare_levels(tuned, base, min_questions=30)
    assert report["eligible"] and report["refresh_required"] is False
    assert report["worst_drop_pp"] == 2.2 and len(report["levels"]) == 4
    assert report["reason"]
    report = gate.compare_levels({level: path for level, path in tuned.items() if level != "off"}, base)
    assert not report["eligible"] and report["refresh_required"] is None


def test_one_level_over_threshold_triggers_model_refresh(gate, tmp_path):
    tuned, base = four_levels(tmp_path)
    path = tuned["high"] / "run_meta.json"
    meta = json.loads(path.read_text())
    meta["spec_decode_delta"]["spec_decode_num_accepted_tokens"] = 650
    path.write_text(json.dumps(meta))
    report = gate.compare_levels(tuned, base)
    assert report["eligible"] and report["refresh_required"] is True
    assert report["worst_drop_pp"] == 15 and "high" in report["reason"]


def test_all_level_gate_rejects_different_question_sets_between_levels(gate, tmp_path):
    tuned, base = four_levels(tmp_path)
    for side in (tuned, base):
        path = side["high"] / "records.jsonl"
        path.write_text(path.read_text().replace('"q0"', '"different-question"'))
    report = gate.compare_levels(tuned, base)
    assert not report["eligible"] and report["refresh_required"] is None
    assert "across levels" in report["reason"]
