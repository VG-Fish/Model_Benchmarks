"""Tests for sweep/stress_lib.py: ramp order (doubling, bisect, saturation, max), step metrics,
steps.csv / summary.json writers, and a round trip through frontier's stress reader."""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sweep import frontier as fx  # noqa: E402
from sweep import stress_lib as sl  # noqa: E402

CID = "swift27b-bf16-base.high.mtp2"
HEADER = ("students,passed,fail_rule,p50_ttft,p90_ttft,p50_ttfa,p90_ttfa,p50_total,p90_total,"
          "tok_s_total,tok_s_per_student,kv_usage_max,preemptions,mtp_accept_len,errors")


# --------------------------------------------------------------------------- helpers

def fake(fail_at: int | None = None, rule="latency", tok_s=lambda s: 100.0 * s):
    """run_step stand-in: counts >= fail_at fail with ``rule`` (a str or students -> str)."""
    def run_step(students: int) -> sl.StepResult:
        failed = fail_at is not None and students >= fail_at
        why = (rule(students) if callable(rule) else rule) if failed else None
        tok = tok_s(students) if callable(tok_s) else tok_s.get(students)
        return sl.StepResult(students=students, passed=not failed, fail_rule=why, tok_s_total=tok)
    return run_step


def order(ramp: sl.Ramp) -> list[int]:
    return [s.students for s in ramp.steps]


def rec(total, ttft=0.5, ttfa=1.0, tokens=100, error=None, **kw):
    return {"ttft_s": ttft, "ttfa_s": ttfa, "total_s": total, "tokens": tokens, "error": error, **kw}


# --------------------------------------------------------------------------- ramp order

def test_pure_doubling_to_max():
    ramp = sl.run_ramp(fake())
    assert order(ramp) == [1, 2, 4, 8, 16, 32, 64, 128, 256]
    assert (ramp.max_students_passed, ramp.end_rule, ramp.hi) == (256, "max", None)


def test_doubling_caps_at_non_power_of_two_max():
    ramp = sl.run_ramp(fake(), max_students=100)
    assert order(ramp) == [1, 2, 4, 8, 16, 32, 64, 100]
    assert (ramp.max_students_passed, ramp.end_rule) == (100, "max")


@pytest.mark.parametrize("fail_at, steps, best", [
    (13, [1, 2, 4, 8, 16, 12, 14, 13], 12),
    (15, [1, 2, 4, 8, 16, 12, 14, 15], 14),
    (16, [1, 2, 4, 8, 16, 12, 14, 15], 15),
    (9, [1, 2, 4, 8, 16, 12, 10, 9], 8),
])
def test_latency_fail_at_16_bisects_between_8_and_16(fail_at, steps, best):
    ramp = sl.run_ramp(fake(fail_at, "latency"))
    assert order(ramp) == steps
    assert (ramp.max_students_passed, ramp.end_rule) == (best, "latency")
    assert ramp.hi - ramp.max_students_passed == 1


def test_preempt_fail():
    ramp = sl.run_ramp(fake(5, "preempt"))
    assert order(ramp) == [1, 2, 4, 8, 6, 5]
    assert (ramp.max_students_passed, ramp.end_rule, ramp.hi) == (4, "preempt", 5)


def test_error_fail_needs_no_bisect_when_adjacent():
    ramp = sl.run_ramp(fake(2, "error"))
    assert order(ramp) == [1, 2]
    assert (ramp.max_students_passed, ramp.end_rule) == (1, "error")


def test_end_rule_is_the_boundary_steps_rule():
    ramp = sl.run_ramp(fake(13, lambda s: "latency" if s >= 14 else "preempt"))
    assert order(ramp) == [1, 2, 4, 8, 16, 12, 14, 13]
    assert [s.fail_rule for s in ramp.steps if not s.passed] == ["latency", "latency", "preempt"]
    assert (ramp.max_students_passed, ramp.end_rule) == (12, "preempt")


def test_first_step_fails_gives_zero():
    ramp = sl.run_ramp(fake(1, "error"))
    assert order(ramp) == [1]
    assert (ramp.max_students_passed, ramp.end_rule, ramp.hi) == (0, "error", 1)


def test_bisect_always_finds_the_boundary():
    for fail_at in range(1, 300):
        ramp = sl.run_ramp(fake(fail_at, "latency"))
        if fail_at > 256:
            assert (ramp.max_students_passed, ramp.end_rule) == (256, "max"), fail_at
        else:
            got = (ramp.max_students_passed, ramp.end_rule, ramp.hi)
            assert got == (fail_at - 1, "latency", fail_at), fail_at
        assert len(ramp.steps) <= 17 and len(set(order(ramp))) == len(ramp.steps), fail_at


def test_saturation_stops_and_the_step_counts():
    tok = {1: 10.0, 2: 20.0, 4: 40.0, 8: 80.0, 16: 82.0}
    ramp = sl.run_ramp(fake(tok_s=tok))
    assert order(ramp) == [1, 2, 4, 8, 16]
    assert (ramp.max_students_passed, ramp.end_rule, ramp.hi) == (16, "saturated", None)


def test_saturation_needs_gain_strictly_below_5_percent():
    tok = {1: 100.0, 2: 105.0, 4: 109.0}
    ramp = sl.run_ramp(fake(tok_s=tok), max_students=8)
    assert order(ramp) == [1, 2, 4]
    assert ramp.end_rule == "saturated"


def test_saturation_beats_max_and_failures_beat_saturation():
    flat = sl.run_ramp(fake(tok_s=lambda s: 50.0), max_students=2)
    assert (order(flat), flat.end_rule, flat.max_students_passed) == ([1, 2], "saturated", 2)
    failed = sl.run_ramp(fake(2, "latency", tok_s=lambda s: 50.0))
    assert (order(failed), failed.end_rule, failed.max_students_passed) == ([1, 2], "latency", 1)


def test_no_saturation_check_while_bisecting_or_without_throughput():
    ramp = sl.run_ramp(fake(13, tok_s=lambda s: 100.0 * min(s, 8)))
    assert ramp.end_rule == "latency" and ramp.max_students_passed == 12
    none = sl.run_ramp(fake(tok_s=lambda s: None), max_students=16)
    assert none.end_rule == "max"


def test_ramp_rejects_wrong_or_late_steps():
    ramp = sl.Ramp(max_students=4)
    with pytest.raises(ValueError):
        ramp.record(sl.StepResult(students=2, passed=True))
    for n in (1, 2, 4):
        assert ramp.next_students() == n
        ramp.record(sl.StepResult(students=n, passed=True))
    assert ramp.done and ramp.next_students() is None
    with pytest.raises(RuntimeError):
        ramp.record(sl.StepResult(students=8, passed=True))
    with pytest.raises(ValueError):
        sl.Ramp(max_students=4, start=8)
    with pytest.raises(ValueError):
        sl.run_ramp(lambda n: sl.StepResult(students=n + 1, passed=True))


def test_on_step_sees_every_step(tmp_path):
    seen = []

    def flush(ramp):
        sl.write_steps_csv(tmp_path / "steps.csv", ramp.steps)
        seen.append(len(ramp.steps))

    ramp = sl.run_ramp(fake(5), on_step=flush)
    assert seen == list(range(1, len(ramp.steps) + 1))
    assert len((tmp_path / "steps.csv").read_text().splitlines()) == len(ramp.steps) + 1


def test_end_rules_and_default_target_match_frontier():
    assert sl.DEFAULT_LATENCY_TARGET_S == fx.DEFAULT_LATENCY_TARGET_S
    assert set(sl.END_RULES) == {"latency", "preempt", "error", "saturated", "max"}


# --------------------------------------------------------------------------- step metrics

def test_evaluate_step_metrics():
    records = [rec(float(t), ttft=t / 10, ttfa=t / 5, tokens=10 * t) for t in range(1, 11)]
    records.append(rec(None, ttft=None, ttfa=None, tokens=999, error="timeout"))
    server = {"kv_usage_max": 0.42, "preemptions": 0, "mtp_accept_len": 2.6}
    step = sl.evaluate_step(4, records, wall_s=11.0, server=server)
    assert step.students == 4 and step.errors == 1
    assert (step.passed, step.fail_rule) == (False, "error")
    assert step.p50_total == pytest.approx(5.5) and step.p90_total == pytest.approx(9.1)
    assert step.p50_ttft == pytest.approx(0.55) and step.p90_ttft == pytest.approx(0.91)
    assert step.p50_ttfa == pytest.approx(1.1) and step.p90_ttfa == pytest.approx(1.82)
    assert step.tok_s_total == pytest.approx(550 / 11.0)
    assert step.tok_s_per_student == pytest.approx(550 / 11.0 / 4)
    assert (step.kv_usage_max, step.preemptions, step.mtp_accept_len) == (0.42, 0, 2.6)


def test_evaluate_step_counts_reasoning_plus_answer_tokens():
    records = [{"total_s": 2.0, "reasoning_tokens": 30, "answer_tokens": 10},
               {"total_s": 3.0, "reasoning_tokens": None, "answer_tokens": 20}]
    step = sl.evaluate_step(2, records, wall_s=6.0)
    assert step.passed and step.tok_s_total == pytest.approx(10.0)
    assert step.p50_ttft is None and step.preemptions is None and step.kv_usage_max is None
    assert sl.evaluate_step(2, records, wall_s=0).tok_s_total is None


@pytest.mark.parametrize("totals, errors, preempt, rule", [
    ([10.0, 20.0, 30.0], 0, 0, None),
    ([10.0, 20.0, 31.0, 40.0], 0, 0, "latency"),
    ([10.0, 40.0], 0, 2, "preempt"),
    ([10.0, 40.0], 1, 2, "error"),
    ([], 0, 0, "error"),
])
def test_fail_rule_priority(totals, errors, preempt, rule):
    records = [rec(t) for t in totals] + [rec(None, error="HTTP 500") for _ in range(errors)]
    step = sl.evaluate_step(8, records, wall_s=10.0, server={"preemptions": preempt})
    assert (step.passed, step.fail_rule) == (rule is None, rule)


def test_latency_target_is_strict_and_configurable():
    records = [rec(30.0)] * 5
    assert sl.evaluate_step(1, records, 5.0).passed
    step = sl.evaluate_step(1, records, 5.0, latency_target_s=20.0)
    assert step.fail_rule == "latency"


# --------------------------------------------------------------------------- writers

def test_steps_csv_header_and_cells(tmp_path):
    steps = [sl.evaluate_step(1, [rec(1.23456789, tokens=7)], 3.0, {"preemptions": 0}),
             sl.StepResult(students=2, passed=False, fail_rule="error", errors=2)]
    path = sl.write_steps_csv(tmp_path / "deep" / "steps.csv", steps)
    lines = path.read_text().splitlines()
    assert lines[0] == HEADER and ",".join(sl.STEPS_COLUMNS) == HEADER
    rows = list(csv.DictReader(lines))
    assert rows[0]["passed"] == "1" and rows[0]["fail_rule"] == ""
    assert rows[0]["p90_total"] == "1.2346" and rows[0]["tok_s_total"] == "2.3333"
    assert rows[0]["preemptions"] == "0" and rows[0]["kv_usage_max"] == ""
    assert (rows[1]["passed"], rows[1]["fail_rule"], rows[1]["errors"]) == ("0", "error", "2")


def test_summary_json_fields(tmp_path):
    ramp = sl.run_ramp(fake(13))
    out = sl.stress_dir(CID, "20261016T120000", results=tmp_path)
    summary = sl.write_run(out, ramp, latency_target_s=25.0, config_id=CID, questions_per_student=2)
    on_disk = json.loads((out / "summary.json").read_text())
    assert on_disk == summary
    assert {k: on_disk[k] for k in ("max_students", "end_rule", "latency_target_s")} == {
        "max_students": 12, "end_rule": "latency", "latency_target_s": 25.0}
    assert (on_disk["n_steps"], on_disk["min_fail_students"]) == (8, 13)
    assert (on_disk["config_id"], on_disk["questions_per_student"]) == (CID, 2)
    assert on_disk["end_rule"] in sl.END_RULES


def test_stress_dir_and_stamp():
    assert re.fullmatch(r"\d{8}T\d{6}", sl.utc_stamp())
    assert sl.stress_dir(CID, "X", results="/r") == Path("/r/stress") / CID / "X"
    assert sl.stress_dir(CID).parent == sl.RESULTS / "stress" / CID


# --------------------------------------------------------------------------- frontier round trip

def test_frontier_reads_written_run(tmp_path):
    sl.write_run(sl.stress_dir(CID, "20261016T090000", tmp_path), sl.run_ramp(fake(5, "preempt")))
    sl.write_run(sl.stress_dir(CID, "20261016T100000", tmp_path), sl.run_ramp(fake(13)))
    assert CID in fx.discover_configs(tmp_path)
    row, scores = fx.load_config(tmp_path, CID)
    assert scores is None
    assert (row["max_students"], row["stress_end_rule"], row["stress_run"]) == (
        12, "latency", "20261016T100000")


def test_frontier_falls_back_to_steps_csv(tmp_path):
    out = sl.stress_dir(CID, "20261016T100000", tmp_path)
    sl.write_run(out, sl.run_ramp(fake(tok_s={1: 10.0, 2: 20.0, 4: 20.5})))
    (out / "summary.json").unlink()
    row, _ = fx.load_config(tmp_path, CID)
    assert (row["max_students"], row["stress_end_rule"]) == (4, None)


def test_frontier_reads_zero_students(tmp_path):
    sl.write_run(sl.stress_dir(CID, "20261016T100000", tmp_path), sl.run_ramp(fake(1, "error")))
    row, _ = fx.load_config(tmp_path, CID)
    assert (row["max_students"], row["stress_end_rule"]) == (0, "error")
