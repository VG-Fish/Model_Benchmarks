"""QLoRA gate: a tuned checkpoint must keep the untuned model's thinking length. At every reasoning
level, mean thinking tokens on the pilot questions must be within --tol (20%) of the untuned
model's, in either direction.

    python quant_qlora/qlora/gate.py <tuned_pilot_run_dir> <untuned_pilot_run_dir> [--tol 0.2]

Each argument is a pilot run dir holding records.jsonl (CONTRACTS.md: fields level, question_id,
reasoning_tokens, error), or a parent dir searched recursively for records.jsonl (one run dir per
config id, so per level, is the normal layout), or several such paths joined by commas. Records
with a different kind are ignored; any error in the selected kind fails the gate. Each side
must hold exactly one checkpoint (config_id prefix), all four levels and the same 30 distinct
questions at each level. Duplicate (level, question) records on one side are averaged.

Thinking off must stay off when the untuned mean is zero. --floor explicitly opts into a
nonzero denominator for legacy comparisons; the sweep uses the strict default of zero.
Prints a table; exit 0 = pass, 1 = fail, 2 = bad input.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

LEVEL_ORDER = ["off", "low", "medium", "high"]


def find_records(spec: str) -> list[Path]:
    files = []
    for part in [p for p in spec.split(",") if p]:
        p = Path(part).expanduser()
        if p.is_file() and p.name == "records.jsonl":
            files.append(p)
        elif (p / "records.jsonl").is_file():
            files.append(p / "records.jsonl")
        elif p.is_dir():
            files += sorted(p.rglob("records.jsonl"))
        else:
            raise FileNotFoundError(f"{p}: no such run dir")
    if not files:
        raise FileNotFoundError(f"{spec}: no records.jsonl found")
    return files


def load_side(spec: str, kind: str) -> tuple[dict, dict]:
    """-> ({(level, question_id): mean reasoning_tokens}, info)."""
    acc = defaultdict(list)
    ckpts, n_err, n_other_kind, files = set(), 0, 0, find_records(spec)
    for f in files:
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if kind != "any" and r.get("kind", kind) != kind:
                n_other_kind += 1
                continue
            if r.get("error"):
                n_err += 1
                continue
            if r.get("config_id"):
                ckpts.add(r["config_id"].split(".")[0])
            count = r.get("reasoning_tokens")
            if isinstance(count, bool) or not isinstance(count, (int, float)) or not math.isfinite(count) or count < 0:
                raise ValueError(f"{f}: missing or invalid reasoning token count")
            if r["level"] not in LEVEL_ORDER or not isinstance(r["question_id"], str) or not r["question_id"]:
                raise ValueError(f"{f}: invalid reasoning level or question id")
            acc[(r["level"], r["question_id"])].append(float(count))
    if len(ckpts) > 1:
        raise ValueError(f"{spec}: records from {len(ckpts)} checkpoints {sorted(ckpts)}; pass one checkpoint's runs")
    means = {k: sum(v) / len(v) for k, v in acc.items()}
    info = {"files": [str(f) for f in files], "ckpt": next(iter(ckpts), None), "n_records": sum(map(len, acc.values())),
            "n_error_skipped": n_err, "n_other_kind_skipped": n_other_kind}
    return means, info


def gate(tuned: dict, untuned: dict, tol: float, floor: float, *, expected_levels=None,
         min_questions=30) -> tuple[bool, list[dict]]:
    expected_levels = LEVEL_ORDER if expected_levels is None else expected_levels
    levels = sorted(set(expected_levels) | {lv for lv, _ in untuned} | {lv for lv, _ in tuned},
                    key=lambda x: (LEVEL_ORDER.index(x) if x in LEVEL_ORDER else 99, x))
    rows, ok = [], True
    for lv in levels:
        qu = {q for l, q in untuned if l == lv}
        qt = {q for l, q in tuned if l == lv}
        common = sorted(qu & qt)
        row = {"level": lv, "n": len(common), "n_untuned": len(qu), "n_tuned": len(qt)}
        if qu != qt or len(common) < min_questions:
            row.update(untuned_mean=None, tuned_mean=None, rel_change=None, passed=False,
                       why="question sets differ" if qu != qt else f"need at least {min_questions} distinct questions")
        else:
            mu = sum(untuned[(lv, q)] for q in common) / len(common)
            mt = sum(tuned[(lv, q)] for q in common) / len(common)
            denominator = max(mu, floor)
            rel = (mt - mu) / denominator if denominator else (0.0 if mt == mu else None)
            row.update(untuned_mean=round(mu, 1), tuned_mean=round(mt, 1),
                       rel_change=round(rel, 4) if rel is not None else None,
                       passed=rel is not None and abs(rel) <= tol,
                       why="thinking appeared from a zero baseline" if rel is None else
                       ("" if abs(rel) <= tol else f"|change| > {tol:.0%}"))
        ok &= row["passed"]
        rows.append(row)
    # All levels must use the same pilot questions, not separate easy subsets per level.
    question_sets = [{q for level, q in side if level == lv} for side in (tuned, untuned) for lv in expected_levels]
    same_pilot = bool(question_sets) and all(q == question_sets[0] for q in question_sets)
    if not same_pilot:
        for row in rows:
            row["passed"] = False
            row["why"] = (row["why"] + "; " if row["why"] else "") + "pilot question sets differ across levels"
    return ok and bool(rows) and same_pilot, rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("tuned", help="tuned pilot run dir(s)")
    ap.add_argument("untuned", help="untuned pilot run dir(s)")
    ap.add_argument("--tol", type=float, default=0.20, help="max relative change of mean thinking tokens")
    ap.add_argument("--floor", type=float, default=0.0, help="explicit legacy denominator floor; default keeps off at zero")
    ap.add_argument("--min-questions", type=int, default=30)
    ap.add_argument("--kind", default="pilot", help='record kind to use ("any" = all)')
    ap.add_argument("--json", default=None, help="also write the result here")
    args = ap.parse_args(argv)
    if not math.isfinite(args.tol) or not 0 <= args.tol <= 1 or not math.isfinite(args.floor) or args.floor < 0 or args.min_questions < 1:
        print("gate: tolerance/floor/question count out of range", file=sys.stderr)
        return 2
    try:
        t, ti = load_side(args.tuned, args.kind)
        u, ui = load_side(args.untuned, args.kind)
    except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError) as e:
        print(f"gate: bad input: {e}", file=sys.stderr)
        return 2
    ok, rows = gate(t, u, args.tol, args.floor, min_questions=args.min_questions)
    if ti["n_error_skipped"] or ui["n_error_skipped"]:
        ok = False
        for row in rows:
            row["passed"] = False
            row["why"] = (row["why"] + "; " if row["why"] else "") + "request errors in gate inputs"
    print(f"QLoRA gate: tuned={ti['ckpt'] or args.tuned}  untuned={ui['ckpt'] or args.untuned}  "
          f"tol=±{args.tol:.0%} (floor {args.floor:g} tok)")
    print(f"{'level':8s} {'n':>3s} {'untuned':>9s} {'tuned':>9s} {'change':>8s}  result")
    for r in rows:
        f = lambda x: "-" if x is None else f"{x:.1f}"  # noqa: E731
        ch = "-" if r["rel_change"] is None else f"{100 * r['rel_change']:+.1f}%"
        print(f"{r['level']:8s} {r['n']:3d} {f(r['untuned_mean']):>9s} {f(r['tuned_mean']):>9s} {ch:>8s}  "
              f"{'PASS' if r['passed'] else 'FAIL'}{'  (' + r['why'] + ')' if r['why'] else ''}")
    print("GATE", "PASS" if ok else "FAIL")
    if args.json:
        Path(args.json).write_text(json.dumps({"pass": ok, "tol": args.tol, "floor": args.floor, "rows": rows,
                                               "tuned": ti, "untuned": ui}, indent=2) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
