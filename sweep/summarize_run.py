"""summary.json for one run directory (sweep/CONTRACTS.md "Records").

Reads records.jsonl + run_meta.json (+ grades.jsonl, + mtp_check.json when present). If there are
no grades and sweep/grade.py exists, runs it first (`python -m sweep.grade <run_dir>`); without
grades eval_score is null.

  python -m sweep.summarize_run RUN_DIR [RUN_DIR...] [--no-grade] [--regrade --eval FILE]
  python -m sweep.summarize_run --all [--results-root results]

summary.json keys: config id parts, kind, sampling, n, n_ok, n_errors, eval_score, n_graded,
p50_/p90_ of ttft_s, ttfa_s, total_s (successful requests only), think_mean, think_p90,
answer_tokens_mean, cap_hit_rate, budget_hit_rate, finish_length_rate, mtp_mean_accept_len,
tool_calls_per_q, tool_time_s_mean, exact_match_vs_mtp0 (from mtp_check.json), serving_mem_gib.
Split token statistics are unavailable when reasoning text contradicts missing/zero reported
reasoning counts; raw records, completion-limit observations and timings remain unchanged.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def pct(values, q: float):
    """Percentile with linear interpolation (numpy's default); None for no values."""
    xs = sorted(v for v in values if v is not None)
    if not xs:
        return None
    pos = (len(xs) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def mean(values):
    xs = [v for v in values if v is not None]
    return sum(xs) / len(xs) if xs else None


def _r(x, nd=4):
    return None if x is None else round(x, nd)


def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def grade(run_dir: Path, eval_path: str | None = None, force: bool = False,
          judge: str | None = None, judge_base_url: str | None = None) -> str:
    """Run the grader (`python -m sweep.grade RUN_DIR`) if it exists and grades are missing (or
    `force`); returns an error string or ''. The grader reads the eval file from run_meta."""
    if not (ROOT / "sweep" / "grade.py").exists() or ((run_dir / "grades.jsonl").exists() and not force):
        return ""
    cmd = [sys.executable, "-m", "sweep.grade", str(run_dir)] + (["--eval", eval_path] if eval_path else [])
    if judge:
        if not judge_base_url:
            return "judge_base_url is required when judge is enabled"
        cmd += ["--judge", judge, "--judge-url", judge_base_url]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")]))}
    try:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=3600, env=env)
    except Exception as e:  # noqa: BLE001
        return f"grader failed: {e}"
    if r.returncode != 0:
        return f"grader exit {r.returncode}: {(r.stderr or r.stdout)[-500:]}"
    return ""


def score_records(recs: list[dict], grades: list[dict]) -> tuple[float | None, int]:
    """CONTRACTS.md scoring rule: a grade with score null (ungraded) is left out; a record with no
    grade or an unparsable score counts 0; seeds are averaged per question, then questions.
    Returns (eval_score, number of record-level scores used)."""
    by_key = {(g.get("question_id"), g.get("seed")): g for g in grades}
    per_q: dict[str, list[float]] = {}
    for r in recs:
        if r.get("error"):
            per_q.setdefault(r["question_id"], []).append(0.0)
            continue
        g = by_key.get((r["question_id"], r.get("seed"))) or by_key.get((r["question_id"], None))
        if g is None:
            per_q.setdefault(r["question_id"], []).append(0.0)
            continue
        if "score" in g and g["score"] is None:
            continue
        try:
            v = float(g.get("score", 0.0))
        except (TypeError, ValueError):
            v = 0.0
        v = min(1.0, max(0.0, v)) if math.isfinite(v) else 0.0
        per_q.setdefault(r["question_id"], []).append(v)
    q_means = [sum(v) / len(v) for v in per_q.values() if v]
    return (sum(q_means) / len(q_means) if q_means else None), sum(len(v) for v in per_q.values())


def summarize(run_dir: Path | str, do_grade: bool = True, write: bool = True,
              eval_path: str | None = None, regrade: bool = False,
              judge: str | None = None, judge_base_url: str | None = None) -> dict:
    run_dir = Path(run_dir)
    recs = read_jsonl(run_dir / "records.jsonl")
    meta = json.loads((run_dir / "run_meta.json").read_text()) if (run_dir / "run_meta.json").exists() else {}
    grade_err = grade(run_dir, eval_path, regrade, judge or meta.get("judge"),
                      judge_base_url or meta.get("judge_base_url")) if do_grade else ""
    grades = read_jsonl(run_dir / "grades.jsonl")
    ok = [r for r in recs if not r.get("error")]

    eval_score, n_graded = None, 0
    if grades:
        eval_score, n_graded = score_records(recs, grades)

    s = {k: meta.get(k) for k in ("config_id", "ckpt_key", "model", "fmt", "train", "level", "k",
                                  "option", "kind", "mechanism", "budget_tokens", "cap_tokens",
                                  "sampling", "concurrency")}
    s.update(run_dir=str(run_dir.relative_to(ROOT)) if run_dir.is_relative_to(ROOT) else str(run_dir),
             complete=meta.get("complete"),
             n=len(recs), n_ok=len(ok), n_errors=len(recs) - len(ok),
             eval_score=_r(eval_score), n_graded=n_graded, grade_error=grade_err or None)
    for f in ("ttft_s", "ttfa_s", "total_s"):
        vals = [r.get(f) for r in ok]
        s[f"p50_{f}"] = _r(pct(vals, 50))
        s[f"p90_{f}"] = _r(pct(vals, 90))
    think = [r.get("reasoning_tokens") or 0 for r in ok]
    s.update(
        think_mean=_r(mean(think), 1), think_p90=_r(pct(think, 90), 1),
        answer_tokens_mean=_r(mean([r.get("answer_tokens") for r in ok]), 1),
        cap_hit_rate=_r(mean([float(bool(r.get("hit_cap"))) for r in ok])),
        budget_hit_rate=_r(mean([float(bool(r.get("hit_budget"))) for r in ok])),
        finish_length_rate=_r(mean([float("length" in (r.get("finish_reason") or "")) for r in ok])),
        mtp_mean_accept_len=meta.get("mtp_mean_accept_len"),
        tool_calls_per_q=_r(mean([len(r.get("tool_calls") or []) for r in ok])),
        tool_time_s_mean=_r(mean([r.get("tool_time_s") or 0.0 for r in ok])),
        exact_match_vs_mtp0=None,
        serving_mem_gib=meta.get("serving_mem_gib"),
    )
    unavailable = sum(bool(str(r.get("reasoning_text") or "").strip())
                      and (r.get("reasoning_tokens") is None or r.get("reasoning_tokens") == 0)
                      for r in ok)
    s.update(reasoning_token_counts_unavailable=bool(unavailable),
             reasoning_token_counts_unavailable_records=unavailable)
    if unavailable:
        # Harmony can emit analysis text while an unimplemented server counter reports zero.
        # Completion totals do not reveal the analysis/final split; do not invent token counts.
        s.update(think_mean=None, think_p90=None, answer_tokens_mean=None, budget_hit_rate=None,
                 token_accounting_note="Reasoning text is present but reported reasoning counts "
                 "are missing or zero; analysis/final token statistics are unavailable.")
    mc = run_dir / "mtp_check.json"
    if mc.exists():
        m = json.loads(mc.read_text())
        s["exact_match_vs_mtp0"] = m.get("exact_match_vs_mtp0")
        s["mtp0_ref_run"] = m.get("ref_run")
    elif meta.get("k") == 0 and meta.get("option") is None:
        s["exact_match_vs_mtp0"] = 1.0   # the MTP-0 run is its own reference
    if write:
        (run_dir / "summary.json").write_text(json.dumps(s, indent=1))
    return s


def all_runs(results_root: Path = RESULTS) -> list[Path]:
    return sorted(p.parent for p in (results_root / "runs").glob("*/*/run_meta.json"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="*")
    ap.add_argument("--all", action="store_true", help="every run under <results-root>/runs")
    ap.add_argument("--results-root", default=str(RESULTS))
    ap.add_argument("--no-grade", action="store_true")
    ap.add_argument("--eval", help="eval JSONL for the grader (default: run_meta.json eval_file)")
    ap.add_argument("--regrade", action="store_true", help="run the grader even if grades.jsonl exists")
    a = ap.parse_args()
    dirs = [Path(d) for d in a.run_dirs] + (all_runs(Path(a.results_root)) if a.all else [])
    if not dirs:
        ap.error("give run directories or --all")
    for d in dirs:
        s = summarize(d.resolve(), do_grade=not a.no_grade, eval_path=a.eval, regrade=a.regrade)
        print(f"{s['config_id']} {s['kind']}: n={s['n']} err={s['n_errors']} score={s['eval_score']} "
              f"p90_total={s['p90_total_s']} think_mean={s['think_mean']} cap_hit={s['cap_hit_rate']} "
              f"accept_len={s['mtp_mean_accept_len']} match_mtp0={s['exact_match_vs_mtp0']} "
              f"mem={s['serving_mem_gib']}")


if __name__ == "__main__":
    main()
