"""Changed eval contents cannot silently certify grades or MTP agreement."""

import hashlib
import json

import pytest

from sweep import frontier, grade, mtp_check


def write_json(path, value):
    path.write_text(json.dumps(value))


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def write_eval(path, answer="4"):
    write_jsonl(path, [{"id": "q1", "category": "arithmetic", "messages": [
        {"role": "user", "content": "What is 2 + 2?"}],
        "grading": {"type": "exact", "answers": [answer]}}])
    return hashlib.sha256(path.read_bytes()).hexdigest()


def completed_run(root, depth=0, *, fingerprint=None, fingerprint_key="eval_sha256_16"):
    cid = f"ornith9b-bf16-base.low.mtp{depth}"
    run = root / "runs" / cid / "eval-20261016T010000"
    run.mkdir(parents=True)
    meta = {"config_id": cid, "kind": "eval", "complete": True,
            "end_utc": "2026-10-16T01:01:00+00:00", "concurrency": 8,
            "sampling": "greedy", "k": depth}
    if fingerprint is not None:
        meta[fingerprint_key] = fingerprint
    write_json(run / "run_meta.json", meta)
    write_jsonl(run / "records.jsonl", [{"question_id": "q1", "seed": 0,
        "answer_text": "4", "finish_reason": "stop", "error": "", "total_s": 10.0}])
    return run


@pytest.mark.parametrize("hash_key,hash_length", [("eval_sha256_16", 16), ("eval_sha256", 64)])
def test_changed_eval_is_refused_before_existing_grades_are_overwritten(tmp_path, hash_key, hash_length):
    # The question ID survives an edit; it cannot establish that these are the same evals.
    eval_file = tmp_path / "eval.jsonl"
    original_sha = write_eval(eval_file)
    run = completed_run(tmp_path, fingerprint=original_sha[:hash_length], fingerprint_key=hash_key)
    grade.grade_run(run, eval_path=eval_file)
    original_grades = (run / "grades.jsonl").read_bytes()
    original_meta = (run / "grades_meta.json").read_bytes()

    write_eval(eval_file, answer="5")

    with pytest.raises(grade.GradeRefusal, match="(?i)eval.*(hash|fingerprint|changed|mismatch)"):
        grade.grade_run(run, eval_path=eval_file, force=True)
    assert (run / "grades.jsonl").read_bytes() == original_grades
    assert (run / "grades_meta.json").read_bytes() == original_meta


def test_same_eval_with_a_short_run_fingerprint_can_be_graded_and_ranked(tmp_path):
    eval_file = tmp_path / "eval.jsonl"
    sha = write_eval(eval_file)
    run = completed_run(tmp_path, fingerprint=sha[:16])
    gm = grade.grade_run(run, eval_path=eval_file)
    analysis = frontier.analyse(tmp_path, n_boot=100)

    assert gm["eval_sha256"] == sha
    assert gm["eval_sha256_mismatch"] is False
    assert analysis.rows[0]["eval_score"] == 1.0
    assert analysis.rows[0]["layer_latency"] == 1
    assert analysis.deployed == 0


def test_frontier_refuses_grades_from_a_different_eval_than_the_measured_run(tmp_path):
    eval_file = tmp_path / "eval.jsonl"
    sha = write_eval(eval_file)
    run = completed_run(tmp_path, fingerprint=sha[:16])
    grade.grade_run(run, eval_path=eval_file)
    grading_meta = json.loads((run / "grades_meta.json").read_text())
    write_json(run / "grades_meta.json", {**grading_meta, "eval_sha256": "0" * 64})

    # A single config is enough: preferring the grading hash would hide the mismatch.
    with pytest.raises(ValueError, match="(?i)eval.*(hash|fingerprint|mismatch|provenance)"):
        frontier.analyse(tmp_path, n_boot=100)


@pytest.mark.parametrize("candidate_hash,agrees", [("a" * 64, True), ("b" * 64, False)])
def test_mtp_agreement_compares_full_and_short_eval_fingerprints(tmp_path, candidate_hash, agrees):
    reference = completed_run(tmp_path, fingerprint="a" * 16)
    candidate = completed_run(tmp_path, depth=1, fingerprint=candidate_hash,
                              fingerprint_key="eval_sha256")

    result = mtp_check.compare(candidate, reference)

    # Identical final text is insufficient when it came from a different eval set.
    assert result["exact_match_vs_mtp0"] == 1.0
    assert result["all_match"] is agrees
    assert bool(result["incompatibilities"]) is (not agrees)
