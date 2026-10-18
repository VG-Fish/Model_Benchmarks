"""The summary, frontier, and CSV agree on damaged grades and deployment limits."""

import csv
import json

from sweep import frontier
from sweep.summarize_run import summarize


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def scored_run(root, cid, records, grades):
    run = root / "runs" / cid / "eval-20261016T010000"
    run.mkdir(parents=True)
    (run / "run_meta.json").write_text(json.dumps({"complete": True, "k": 0,
        "concurrency": 8, "sampling": "greedy", "n_requests": len(records),
        "n_done": len(records), "eval_sha256_16": "same-eval"}))
    write_jsonl(run / "records.jsonl", records)
    write_jsonl(run / "grades.jsonl", grades)
    return run


def test_damaged_grade_rows_count_zero_without_dropping_their_questions(tmp_path):
    # Four seeds for one question must not give it four times another question's weight.
    records = [{"question_id": "mixed", "seed": seed, "total_s": 10}
               for seed in range(4)]
    records += [{"question_id": q, "seed": 0, "total_s": 10}
                for q in ("ungraded", "missing", "failed", "numeric-string", "broken")]
    records += [{"question_id": "clipped", "seed": seed, "total_s": 10}
                for seed in range(2)]
    records[6]["error"] = "connection closed after partial answer"
    grades = [{"question_id": "mixed", "seed": seed, "score": score}
              for seed, score in enumerate([1, "NaN", "Infinity", "invalid"])]
    grades += [{"question_id": "ungraded", "seed": 0, "score": None},
               {"question_id": "failed", "seed": 0, "score": 1},
               {"question_id": "numeric-string", "seed": 0, "score": "0.75"},
               {"question_id": "broken", "seed": 0},  # Not an explicit null grade.
               {"question_id": "clipped", "seed": 0, "score": -0.25},
               {"question_id": "clipped", "seed": 1, "score": 1.5}]
    cid = "ornith9b-bf16-base.low.mtp0"
    run = scored_run(tmp_path, cid, records, grades)

    summary = summarize(run, do_grade=False)
    scores = frontier.question_scores(run)
    analysis = frontier.analyse(tmp_path, n_boot=100)
    csv_file = frontier.write_csv(analysis, tmp_path / "frontier.csv")
    with csv_file.open() as stream:
        csv_row, = csv.DictReader(stream)

    assert scores == {"mixed": 0.25, "missing": 0.0, "failed": 0.0,
                      "numeric-string": 0.75, "broken": 0.0, "clipped": 0.5}
    assert summary["eval_score"] == 0.25
    assert summary["n_graded"] == 10
    assert summary["n_errors"] == 1
    assert analysis.rows[0]["eval_score"] == 0.25
    assert analysis.rows[0]["n_questions"] == 6
    assert csv_row["eval_score"] == "0.25"
    assert csv_row["n_questions"] == "6"


def test_deployment_requires_strict_latency_limit_and_deterministic_ties(tmp_path):
    boundary = "swift27b-bf16-base.low.mtp0"
    first_tie = "ornith9b-bf16-base.high.mtp0"
    second_tie = "ornith9b-bf16-base.low.mtp0"
    for cid, seconds, score in [(boundary, 30, 1), (second_tie, 10, 0), (first_tie, 10, 0)]:
        records = [{"question_id": "q1", "seed": 0, "total_s": seconds}]
        grades = [{"question_id": "q1", "seed": 0, "score": score}]
        summarize(scored_run(tmp_path, cid, records, grades), do_grade=False)

    analysis = frontier.analyse(tmp_path, latency_target_s=30, n_boot=100)

    # The accurate point at exactly the target remains on the frontier but cannot deploy.
    by_id = {row["config_id"]: row for row in analysis.rows}
    assert by_id[boundary]["layer_latency"] == 1
    assert by_id[boundary]["deployed"] == 0
    assert analysis.rows[analysis.deployed]["config_id"] == first_tie
    assert sum(row["deployed"] for row in analysis.rows) == 1
