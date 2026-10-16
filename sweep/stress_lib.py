"""Pure logic for the student stress ramp (sweep/CONTRACTS.md "Stress ramps"); no networking.

The closed-loop driver (sweep/stress.py) runs one step per student count and hands the results here:

  def run_step(students: int) -> StepResult:
      records, wall_s, server = ...            # drive `students` closed-loop clients
      return evaluate_step(students, records, wall_s, server, latency_target_s=30.0)

  ramp = run_ramp(run_step, max_students=256, on_step=lambda r: write_steps_csv(out / "steps.csv", r.steps))
  write_run(stress_dir(config_id), ramp, latency_target_s=30.0, config_id=config_id)

Step order: 1, 2, 4, ... doubling to ``max_students``. A step fails on any error or timeout
(``error``), any preemption (``preempt``) or p90 total time over the target (``latency``), checked in
that order. After the first failure a binary search between the last passing and the first failing
count runs until they are one apart; ``end_rule`` is the boundary step's fail rule. While doubling, a
passing step whose total tok/s rose less than 5% over the previous passing step ends the ramp as
``saturated`` (the step counts, no search). Passing the step at ``max_students`` ends it as ``max``.
"""
from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

from sweep.summarize_run import RESULTS, pct

DEFAULT_LATENCY_TARGET_S = 30.0
DEFAULT_MAX_STUDENTS = 256
SATURATION_GAIN = 0.05
END_RULES = ("latency", "preempt", "error", "saturated", "max")


@dataclass
class StepResult:
    students: int
    passed: bool
    fail_rule: str | None = None
    p50_ttft: float | None = None
    p90_ttft: float | None = None
    p50_ttfa: float | None = None
    p90_ttfa: float | None = None
    p50_total: float | None = None
    p90_total: float | None = None
    tok_s_total: float | None = None
    tok_s_per_student: float | None = None
    kv_usage_max: float | None = None
    preemptions: int | None = None
    mtp_accept_len: float | None = None
    errors: int = 0


STEPS_COLUMNS = tuple(f.name for f in fields(StepResult))


def _tokens(rec: dict) -> int:
    if rec.get("tokens") is not None:
        return int(rec["tokens"])
    return int(rec.get("reasoning_tokens") or 0) + int(rec.get("answer_tokens") or 0)


def fail_rule(errors: int, n_ok: int, preemptions: int | None, p90_total: float | None,
              latency_target_s: float) -> str | None:
    """The first rule a step breaks (error, preempt, latency), or None when it passes."""
    if errors or not n_ok:
        return "error"
    if preemptions:
        return "preempt"
    if p90_total is not None and p90_total > latency_target_s:
        return "latency"
    return None


def evaluate_step(students: int, records: Iterable[dict], wall_s: float | None,
                  server: dict | None = None,
                  latency_target_s: float = DEFAULT_LATENCY_TARGET_S) -> StepResult:
    """One steps.csv row from the step's request records and server stats.

    ``records`` carry ``ttft_s, ttfa_s, total_s``, ``error`` (truthy for errors and timeouts) and
    ``tokens`` or ``reasoning_tokens`` + ``answer_tokens``; latencies and tok/s count successful
    requests only. ``server`` may carry ``kv_usage_max, preemptions, mtp_accept_len``."""
    records = list(records)
    ok = [r for r in records if not r.get("error")]
    server = server or {}
    errors = len(records) - len(ok)
    preempt = server.get("preemptions")
    preempt = None if preempt is None else int(preempt)
    lat = {k: [r.get(f"{k}_s") for r in ok] for k in ("ttft", "ttfa", "total")}
    tok_s = sum(_tokens(r) for r in ok) / wall_s if wall_s and wall_s > 0 else None
    p90_total = pct(lat["total"], 90)
    rule = fail_rule(errors, len(ok), preempt, p90_total, latency_target_s)
    return StepResult(
        students=students, passed=rule is None, fail_rule=rule,
        p50_ttft=pct(lat["ttft"], 50), p90_ttft=pct(lat["ttft"], 90),
        p50_ttfa=pct(lat["ttfa"], 50), p90_ttfa=pct(lat["ttfa"], 90),
        p50_total=pct(lat["total"], 50), p90_total=p90_total,
        tok_s_total=tok_s, tok_s_per_student=None if tok_s is None else tok_s / students,
        kv_usage_max=server.get("kv_usage_max"), preemptions=preempt,
        mtp_accept_len=server.get("mtp_accept_len"), errors=errors)


class Ramp:
    """Step controller: ask ``next_students()``, run that step, ``record()`` it, until ``done``."""

    def __init__(self, max_students: int = DEFAULT_MAX_STUDENTS, start: int = 1,
                 saturation_gain: float = SATURATION_GAIN):
        if not 1 <= start <= max_students:
            raise ValueError(f"need 1 <= start ({start}) <= max_students ({max_students})")
        self.max_students, self.saturation_gain = max_students, saturation_gain
        self.steps: list[StepResult] = []
        self.lo = 0                       # largest passing count
        self.hi: int | None = None        # smallest failing count
        self.hi_rule: str | None = None
        self.end_rule: str | None = None
        self._next: int | None = start
        self._prev_pass: StepResult | None = None

    @property
    def done(self) -> bool:
        return self.end_rule is not None

    @property
    def max_students_passed(self) -> int:
        return self.lo

    def next_students(self) -> int | None:
        return None if self.done else self._next

    def _saturated(self, step: StepResult) -> bool:
        prev = self._prev_pass
        if prev is None or not prev.tok_s_total or step.tok_s_total is None:
            return False
        return (step.tok_s_total - prev.tok_s_total) / prev.tok_s_total < self.saturation_gain

    def _finish(self, rule: str) -> None:
        self.end_rule, self._next = rule, None

    def record(self, step: StepResult) -> None:
        if self.done:
            raise RuntimeError("ramp already finished")
        if step.students != self._next:
            raise ValueError(f"expected a step at {self._next} students, got {step.students}")
        self.steps.append(step)
        s = step.students
        searching = self.hi is not None
        if step.passed:
            self.lo = s
        else:
            self.hi, self.hi_rule = s, step.fail_rule or "error"
        if not searching and step.passed:
            if self._saturated(step):
                return self._finish("saturated")
            if s >= self.max_students:
                return self._finish("max")
            self._prev_pass, self._next = step, min(2 * s, self.max_students)
            return
        if self.hi - self.lo <= 1:
            return self._finish(self.hi_rule)
        self._next = (self.lo + self.hi) // 2

    def summary(self, latency_target_s: float, **extra) -> dict:
        return {"max_students": self.lo, "end_rule": self.end_rule,
                "latency_target_s": latency_target_s, "n_steps": len(self.steps),
                "min_fail_students": self.hi, **extra}


def run_ramp(run_step: Callable[[int], StepResult], max_students: int = DEFAULT_MAX_STUDENTS,
             start: int = 1, saturation_gain: float = SATURATION_GAIN,
             on_step: Callable[[Ramp], None] | None = None) -> Ramp:
    """Drive ``run_step(students)`` through a full ramp; ``on_step(ramp)`` after every step."""
    ramp = Ramp(max_students, start, saturation_gain)
    while (n := ramp.next_students()) is not None:
        ramp.record(run_step(n))
        if on_step:
            on_step(ramp)
    return ramp


# --------------------------------------------------------------------------- output

def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")


def stress_dir(config_id: str, stamp: str | None = None, results: Path | str = RESULTS) -> Path:
    """``<results>/stress/<config_id>/<UTC stamp>/`` (not created)."""
    return Path(results) / "stress" / config_id / (stamp or utc_stamp())


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return int(value)
    return round(value, 4) if isinstance(value, float) else value


def write_steps_csv(path: Path | str, steps: Iterable[StepResult]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(STEPS_COLUMNS)
        for step in steps:
            row = asdict(step)
            w.writerow([_cell(row[c]) for c in STEPS_COLUMNS])
    return path


def write_summary(path: Path | str, summary: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n")
    return path


def write_run(out_dir: Path | str, ramp: Ramp, latency_target_s: float = DEFAULT_LATENCY_TARGET_S,
              **extra) -> dict:
    """Write steps.csv and summary.json for a finished ramp; returns the summary."""
    out_dir = Path(out_dir)
    write_steps_csv(out_dir / "steps.csv", ramp.steps)
    summary = ramp.summary(latency_target_s, **extra)
    write_summary(out_dir / "summary.json", summary)
    return summary
