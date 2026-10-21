"""Unimplemented server token counters must not turn observed reasoning into thinking-off."""
from __future__ import annotations

import json

import pytest

from sweep.summarize_run import summarize


def make_run(tmp_path, rows):
    metadata = {"complete": True, "kind": "eval", "k": 0, "option": None,
                "level": "native-low", "mechanism": "native_effort"}
    (tmp_path / "run_meta.json").write_text(json.dumps(metadata))
    records = []
    for i, row in enumerate(rows):
        records.append({"question_id": str(i), "seed": 0, "error": "", "total_s": 10 + i,
                        "ttft_s": 1, "ttfa_s": 2, "finish_reason": "stop", "hit_cap": False,
                        "hit_budget": False, **row})
    (tmp_path / "records.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    (tmp_path / "grades.jsonl").write_text("".join(json.dumps({"question_id": row["question_id"],
                                                              "seed": 0, "score": 1}) + "\n"
                                                   for row in records))
    return tmp_path


@pytest.mark.parametrize("reported", [0, None])
def test_observed_reasoning_with_unavailable_count_does_not_publish_false_zero(tmp_path, reported):
    run = make_run(tmp_path, [{"reasoning_text": "Calculate the current.", "reasoning_tokens": reported,
                               "answer_tokens": 200}])
    raw = (run / "records.jsonl").read_bytes()
    result = summarize(run, do_grade=False)
    assert result["think_mean"] is None
    assert result["think_p90"] is None
    assert result["answer_tokens_mean"] is None
    assert result["cap_hit_rate"] == 0
    assert result["budget_hit_rate"] is None
    assert result["reasoning_token_counts_unavailable"] is True
    assert result["reasoning_token_counts_unavailable_records"] == 1
    assert result["eval_score"] == 1
    assert result["p90_total_s"] == 10
    assert (run / "records.jsonl").read_bytes() == raw


def test_missing_counts_do_not_bias_a_mixed_run_average(tmp_path):
    run = make_run(tmp_path, [{"reasoning_text": "Reasoning.", "reasoning_tokens": 0, "answer_tokens": 50},
                               {"reasoning_text": "Reasoning.", "reasoning_tokens": 40, "answer_tokens": 10}])
    result = summarize(run, do_grade=False)
    assert result["think_mean"] is None
    assert result["answer_tokens_mean"] is None
    assert result["reasoning_token_counts_unavailable_records"] == 1


def test_real_direct_answers_keep_zero_reasoning_and_answer_counts(tmp_path):
    run = make_run(tmp_path, [{"reasoning_text": "", "reasoning_tokens": 0, "answer_tokens": 25}])
    result = summarize(run, do_grade=False)
    assert result["think_mean"] == 0
    assert result["answer_tokens_mean"] == 25
    assert result["reasoning_token_counts_unavailable"] is False


def test_positive_reasoning_counters_keep_existing_statistics(tmp_path):
    run = make_run(tmp_path, [{"reasoning_text": "Reasoning.", "reasoning_tokens": 30, "answer_tokens": 20,
                               "hit_cap": True, "hit_budget": True}])
    result = summarize(run, do_grade=False)
    assert result["think_mean"] == 30
    assert result["think_p90"] == 30
    assert result["answer_tokens_mean"] == 20
    assert result["cap_hit_rate"] == 1
    assert result["budget_hit_rate"] == 1
    assert result["reasoning_token_counts_unavailable"] is False


def test_terminal_cap_evidence_survives_missing_reasoning_counter(tmp_path):
    run = make_run(tmp_path, [{"reasoning_text": "Still reasoning.", "reasoning_tokens": 0,
                               "answer_tokens": 6144, "finish_reason": "length", "hit_cap": True}])
    result = summarize(run, do_grade=False)
    assert result["cap_hit_rate"] == 1
    assert result["finish_length_rate"] == 1
    assert result["think_mean"] is None
    assert result["budget_hit_rate"] is None
