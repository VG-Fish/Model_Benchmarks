"""Assess whether tuned MTP-depth-1 acceptance fell by more than 10 percentage points.

  python -m quant_qlora.mtp.gate TUNED_RUN BASE_RUN --out results/mtp_refresh_gate.json

Exit 0: keep the current head; 1: refresh is required; 2: evidence is insufficient.
Legacy smoke JSON can be inspected, but can never authorize training. This module
does not train or mutate checkpoints. The refresh implementation blocker and the
required training artifacts are documented in quant_qlora/mtp/README.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

from sweep.registry import LEVELS, parse_config_id

TRAINING_BLOCKER = (
    "A differentiable Qwen3.5 MTP forward has not been numerically matched to the installed "
    "vLLM implementation, and tuned-model token/hidden-state training captures do not exist. "
    "Transformers 5.17 drops mtp.*; generic Trainer cannot refresh this head."
)


def _counter(value, name, blockers):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0 or int(value) != value):
        blockers.append(f"missing or invalid {name} counter delta")
        return None
    return int(value)


def _load(path: Path):
    legacy = path.is_file()
    meta_path = path if legacy else path / "run_meta.json"
    meta = json.loads(meta_path.read_text())
    blockers = []
    if legacy:
        blockers.append("legacy smoke lacks comparable complete run metadata and paired eval coverage")
        records = meta.get("results", [])
        counters = (meta.get("spec") or {}).get("counters_delta", {})
    else:
        records = [json.loads(line) for line in (path / "records.jsonl").read_text().splitlines() if line.strip()]
        counters = meta.get("spec_decode_delta") or {}
        if meta.get("complete") is not True:
            blockers.append("run is incomplete")
        if meta.get("k") != 1:
            blockers.append("requires MTP depth 1")
        if meta.get("sampling") != "greedy" or meta.get("n_samples") != 1:
            blockers.append("requires greedy sampling with one sample")
        if meta.get("concurrency") != 8:
            blockers.append("requires the reference load of 8 students")
        if not meta.get("eval_sha256_16") or not isinstance(meta.get("request_extras"), dict):
            blockers.append("missing eval fingerprint or reasoning request settings")
        if meta.get("n_requests") != len(records) or meta.get("n_done") != len(records):
            blockers.append("request coverage does not match run metadata")
    normalized = {k.removeprefix("vllm:").removesuffix("_total"): v for k, v in counters.items()}
    drafts = _counter(normalized.get("spec_decode_num_drafts"), "draft", blockers)
    tokens = _counter(normalized.get("spec_decode_num_draft_tokens"), "draft-token", blockers)
    accepted = _counter(normalized.get("spec_decode_num_accepted_tokens"), "accepted-token", blockers)
    rate = None
    if drafts is not None and accepted is not None:
        if drafts == 0 or accepted > drafts or tokens != drafts:
            blockers.append("depth-one counters require drafts > 0, accepted <= drafts and draft_tokens == drafts")
        else:
            rate = Fraction(accepted, drafts)
    if any(row.get("error") for row in records):
        blockers.append("request errors in measured records")
    if any(row.get("finish_reason") != "stop" for row in records):
        blockers.append("measured generations must end naturally (finish_reason=stop)")
    if not legacy and any(row.get("temperature") != 0 or row.get("seed") != 0 or row.get("n_samples") != 1
                          for row in records):
        blockers.append("records require temperature 0, seed 0 and one sample")
    keys = [(row.get("question_id"), row.get("seed")) for row in records]
    if not legacy and (any(not isinstance(q, str) or not q for q, _ in keys) or len(set(keys)) != len(keys)):
        blockers.append("missing or duplicate question/seed keys")
    parts = None
    if not legacy:
        try:
            parts = parse_config_id(meta["config_id"])
            if parts["k"] != 1 or parts["ckpt_key"] != meta.get("ckpt_key") or parts["level"] != meta.get("level"):
                blockers.append("config id disagrees with checkpoint, level or depth-one metadata")
        except (ValueError, KeyError):
            blockers.append("missing or invalid configuration id")
    summary = {"path": str(path), "metadata_sha256": hashlib.sha256(meta_path.read_bytes()).hexdigest(),
               "config_id": meta.get("config_id"), "n_records": len(records),
               "natural_end_requests": sum(row.get("finish_reason") == "stop" for row in records),
               "length_terminated_requests": sum(row.get("finish_reason") == "length" for row in records),
               "drafts": drafts, "draft_tokens": tokens, "accepted_tokens": accepted,
               "acceptance_rate": float(rate) if rate is not None else None, "legacy": legacy}
    return summary, meta, set(keys), rate, parts, blockers


def compare_runs(tuned_path, base_path, *, threshold_pp=10.0, min_questions=50):
    """A fail-closed trigger from comparable complete depth-one counter deltas."""
    if not math.isfinite(threshold_pp) or not 0 <= threshold_pp <= 100 or min_questions < 1:
        raise ValueError("threshold must be in [0,100] percentage points and min_questions must be positive")
    tuned, tm, tk, tr, tp, te = _load(Path(tuned_path))
    base, bm, bk, br, bp, be = _load(Path(base_path))
    blockers = [f"tuned: {problem}" for problem in te] + [f"base: {problem}" for problem in be]
    if tk != bk or len(tk) < min_questions:
        blockers.append(f"need the same >= {min_questions} distinct question/seed pairs")
    for setting in ("level", "kind", "concurrency", "sampling", "n_samples", "eval_sha256_16", "request_extras"):
        if tm.get(setting) != bm.get(setting):
            blockers.append(f"incompatible {setting}")
    if tp and bp:
        if bp["train"] != "base" or tp["train"] == "base":
            blockers.append("compare a trained checkpoint against its untuned base")
        if any(tp[key] != bp[key] for key in ("model", "fmt", "level", "option")):
            blockers.append("base and tuned must use the same model, weight format, level and serving option")
    drop = br - tr if br is not None and tr is not None else None
    eligible = not blockers
    refresh = drop > Fraction(str(threshold_pp)) / 100 if eligible and drop is not None else None
    reason = ("; ".join(blockers) if blockers else
              f"acceptance dropped {float(drop * 100):.6g} pp; "
              + (f"exceeds {threshold_pp:g} pp" if refresh else f"does not exceed {threshold_pp:g} pp"))
    return {"eligible": eligible,
            "decision": "insufficient_evidence" if not eligible else "refresh_required" if refresh else "keep_head",
            "refresh_required": refresh, "threshold_pp": threshold_pp, "reason": reason,
            "observed_drop_pp": round(float(drop * 100), 6) if drop is not None else None,
            "min_questions": min_questions, "base": base, "tuned": tuned, "blockers": blockers,
            "training_implemented": False, "training_blocker": TRAINING_BLOCKER}


def compare_levels(tuned_dirs: dict, base_dirs: dict, *, threshold_pp=10.0, min_questions=30):
    """Model-level gate: every reasoning level must be comparable and end naturally.

    ``tuned_dirs`` and ``base_dirs`` map off/low/medium/high to gate-run directories.
    Any eligible level dropping strictly more than the threshold requires a refresh;
    an ineligible or missing level keeps the overall decision unknown and fails closed.
    """
    levels, blockers, coverage = {}, [], []
    tuned_keys, base_keys = set(), set()
    if set(tuned_dirs) != set(LEVELS) or set(base_dirs) != set(LEVELS):
        blockers.append("need exactly off, low, medium and high on both sides")
    for level in LEVELS:
        if level not in tuned_dirs or level not in base_dirs:
            continue
        result = compare_runs(tuned_dirs[level], base_dirs[level], threshold_pp=threshold_pp,
                              min_questions=min_questions)
        levels[level] = result
        if not result["eligible"]:
            blockers.append(f"{level}: {result['reason']}")
        for label, paths, checkpoints in (("tuned", tuned_dirs, tuned_keys), ("base", base_dirs, base_keys)):
            _, meta, keys, _, _, _ = _load(Path(paths[level]))
            checkpoints.add(meta.get("ckpt_key"))
            coverage.append(keys)
            if meta.get("level") != level:
                blockers.append(f"{label} {level}: run level does not match its map key")
    if coverage and any(keys != coverage[0] for keys in coverage):
        blockers.append("question/seed sets differ across levels")
    if len(tuned_keys) > 1 or len(base_keys) > 1:
        blockers.append("each side must use one checkpoint across all levels")
    eligible = not blockers and len(levels) == len(LEVELS)
    triggers = [level for level, result in levels.items() if result["refresh_required"]]
    drops = [result["observed_drop_pp"] for result in levels.values() if result["observed_drop_pp"] is not None]
    worst = max(drops) if drops else None
    return {"eligible": eligible, "refresh_required": bool(triggers) if eligible else None,
            "reason": "; ".join(blockers) if blockers else
                (f"refresh required at {', '.join(triggers)}" if triggers else f"head retained; worst drop {worst:g} pp"),
            "worst_drop_pp": worst, "threshold_pp": threshold_pp, "min_questions": min_questions,
            "levels": levels, "blockers": blockers, "training_implemented": False,
            "training_blocker": TRAINING_BLOCKER}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tuned", type=Path)
    ap.add_argument("base", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threshold-pp", type=float, default=10.0)
    ap.add_argument("--min-questions", type=int, default=50)
    args = ap.parse_args(argv)
    try:
        report = compare_runs(args.tuned, args.base, threshold_pp=args.threshold_pp, min_questions=args.min_questions)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"mtp gate: {exc}", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{report['decision']}: observed drop {report['observed_drop_pp']} pp; report {args.out}")
    return 2 if not report["eligible"] else int(report["refresh_required"])


if __name__ == "__main__":
    sys.exit(main())
