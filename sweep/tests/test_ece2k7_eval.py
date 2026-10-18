"""Check the ECE 20007 answer keys against the actual sweep grader.

Literal reference answers and common mistakes are authored with each question;
they are independent of the grading spec, so a bad value/unit/key fails here.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sweep.grade import grade_answer, grade_records, grade_run, is_correct, load_eval  # noqa: E402
from sweep.run_eval import load_items, warmup_messages  # noqa: E402


@pytest.fixture(scope="module")
def items():
    path = ROOT / "evals/ece2k7.jsonl"
    assert path.is_file(), "The ECE 20007 eval set has not been created"
    return list(load_eval(path).values())


def test_reference_answers_pass_the_real_grader(items):
    for item in items:
        result = grade_answer(item, item["reference"])
        assert is_correct(result), (item["id"], item["reference"], result)
        for answer in item["validation"].get("accepted_answers", []):
            result = grade_answer(item, answer)
            assert is_correct(result), (item["id"], answer, result)


def test_common_mistakes_and_empty_answers_fail(items):
    for item in items:
        mistakes = item["validation"]["rejected_answers"]
        assert mistakes, item["id"]
        for answer in ["", *mistakes]:
            result = grade_answer(item, answer)
            assert result["score"] == 0 and not is_correct(result), (item["id"], answer, result)


def test_multiple_choice_distractors_fail(items):
    for item in items:
        if item["grading"]["type"] == "exact":
            for letter in "ABCD":
                if letter not in item["grading"]["answers"]:
                    assert not is_correct(grade_answer(item, f"Final answer: {letter}")), item["id"]


def test_full_run_is_scored_without_a_judge(items):
    records = [{"question_id": item["id"], "answer_text": item["reference"]} for item in items]
    grades = grade_records(records, {item["id"]: item for item in items})
    assert len(grades) == len(records)
    assert all(row["score"] == 1 and is_correct(row) for row in grades)


def test_pilot_and_mtp_subsets_keep_topic_coverage(items):
    # The runner takes the first 30/50 items; a topic-sorted file would bias them.
    topics = {item["category"] for item in items}
    assert len(items) >= 72 and len(topics) >= 12
    for count in (30, 50):
        coverage = Counter(item["category"] for item in items[:count])
        assert set(coverage) == topics
        assert max(coverage.values()) - min(coverage.values()) <= 1


def test_eval_prompts_and_warmups_are_distinct(items):
    loaded = load_items(ROOT / "evals/ece2k7.jsonl")
    assert [item["id"] for item in loaded] == [item["id"] for item in items]
    system = items[0]["messages"][0]
    assert system["role"] == "system"
    prompts = {item["messages"][-1]["content"] for item in items}
    assert len(prompts) == len(items)
    for item in items:
        assert item["messages"][0] == system
        assert [message["role"] for message in item["messages"]] == ["system", "user"]
    for messages in warmup_messages(ROOT / "sweep/warmup.jsonl", items, 8):
        assert messages[0] == system
        assert messages[-1]["content"] not in prompts


def test_saved_run_reports_all_topics_and_both_answer_types(items, tmp_path):
    # Alternating the key and a known mistake must produce 50%, with no
    # questions silently ungraded or missing from the saved score artifacts.
    run = tmp_path / "run"
    run.mkdir()
    eval_path = ROOT / "evals/ece2k7.jsonl"
    (run / "run_meta.json").write_text(json.dumps({
        "complete": True, "end_utc": "2026-10-18T00:00:00+00:00",
        "eval_sha256_16": hashlib.sha256(eval_path.read_bytes()).hexdigest()[:16],
    }))
    records = []
    for item in items:
        for seed, answer in enumerate((item["reference"], item["validation"]["rejected_answers"][0])):
            records.append({"question_id": item["id"], "seed": seed, "answer_text": answer})
    (run / "records.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))

    meta = grade_run(run, eval_path=eval_path)

    assert meta["n_records"] == 144
    assert meta["n_graded"] == 144
    assert meta["n_pass"] == 72
    assert meta["n_ungraded"] == 0
    assert meta["mean_score"] == 0.5
    assert set(meta["by_category"]) == {item["category"] for item in items}
    saved = [json.loads(line) for line in (run / "grades.jsonl").read_text().splitlines()]
    assert [row["score"] for row in saved] == [1.0, 0.0] * 72
