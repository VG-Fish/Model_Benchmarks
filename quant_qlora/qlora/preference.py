"""Build audited DPO pairs from graded natural completions, without GPU dependencies."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

try:
    from .traces import (LEVELS, add_data_args, check_disjoint, completion_tokens, data_inputs,
                         data_manifest, make_judge, natural_trace, read_jsonl)
except ImportError:
    from traces import (LEVELS, add_data_args, check_disjoint, completion_tokens, data_inputs,
                        data_manifest, make_judge, natural_trace, read_jsonl)
from sweep.grade import grade_answer, is_correct


def assistant(sample):
    message = {"role": "assistant", "content": sample["answer_text"]}
    if sample.get("reasoning_text"):
        message["reasoning_content"] = sample["reasoning_text"]
    return message


def preference_margin(chosen, rejected, ref_chosen, ref_rejected, beta):
    """DPO log-ratio margin, shared by scalar preflight tests and the tensor trainer."""
    return beta * ((chosen - rejected) - (ref_chosen - ref_rejected))


def build_pairs(items, samples, eval_items, *, seed=0, judge=None, min_length_ratio=1.2,
                semantic_encoder=None, semantic_threshold=0.88):
    check_disjoint(items, eval_items, semantic_encoder=semantic_encoder,
                   semantic_threshold=semantic_threshold)
    if min_length_ratio <= 1:
        raise ValueError("min_length_ratio must exceed 1")
    by_id = {item["id"]: item for item in items}
    groups = defaultdict(list)
    skipped = Counter()
    for sample in samples:
        qid, level = sample.get("question_id"), sample.get("level")
        if qid not in by_id or level not in LEVELS or not natural_trace(sample):
            skipped["unknown_or_incomplete"] += 1
            continue
        if sample.get("prompt_messages", by_id[qid]["messages"]) != by_id[qid]["messages"]:
            raise ValueError(f"{qid}: trace was generated from a different prompt")
        grade = grade_answer(by_id[qid], sample["answer_text"], judge)
        if grade["score"] is not None:
            groups[qid, level].append((sample, grade))
    pairs = []
    for (qid, level), group in sorted(groups.items()):
        correct = sorted((p for p in group if is_correct(p[1])), key=lambda p: completion_tokens(p[0]))
        wrong = sorted((p for p in group if not is_correct(p[1])), key=lambda p: completion_tokens(p[0]))
        if not correct:
            skipped["no_correct_sample"] += 1
            continue
        chosen, chosen_grade = correct[0]
        if wrong:
            rejected, rejected_grade = wrong[0]
            basis = "correctness"
        elif len(correct) > 1 and completion_tokens(correct[-1][0]) >= min_length_ratio * completion_tokens(chosen):
            rejected, rejected_grade = correct[-1]
            basis = "shorter_correct"
        else:
            skipped["no_useful_rejection"] += 1
            continue
        if chosen.get("chat_template_kwargs") != rejected.get("chat_template_kwargs"):
            raise ValueError(f"{qid}: preference completions use different template controls")
        if assistant(chosen) == assistant(rejected):
            skipped["identical_completions"] += 1
            continue
        pairs.append({"id": f"{qid}:{level}", "question_id": qid, "level": level,
                      "prompt": by_id[qid]["messages"], "chosen": assistant(chosen),
                      "rejected": assistant(rejected), "chosen_trace": chosen, "rejected_trace": rejected,
                      "chat_template_kwargs": chosen["chat_template_kwargs"], "basis": basis,
                      "chosen_grade": chosen_grade, "rejected_grade": rejected_grade})
    by_level = {level: [pair for pair in pairs if pair["level"] == level] for level in LEVELS}
    n = min(map(len, by_level.values()))
    if not n:
        raise ValueError("no usable preference pair at one or more reasoning levels")
    balanced = []
    rng = random.Random(seed)
    for values in by_level.values():
        rng.shuffle(values)
        balanced.extend(values[:n])
    return balanced, {"n_pairs": len(balanced), "levels": {level: n for level in LEVELS},
                      "by_basis": dict(Counter(p["basis"] for p in balanced)), "skipped": dict(skipped)}


def validate_pairs(pairs, items, eval_items, *, judge=None, semantic_encoder=None,
                   semantic_threshold=0.88):
    """Recheck prompt provenance and correctness before touching model weights."""
    check_disjoint(items, eval_items, semantic_encoder=semantic_encoder,
                   semantic_threshold=semantic_threshold)
    by_id = {item["id"]: item for item in items}
    seen = set()
    for pair in pairs:
        qid, level = pair.get("question_id"), pair.get("level")
        if qid not in by_id or level not in LEVELS or (qid, level) in seen:
            raise ValueError("unknown or duplicate preference question/level")
        seen.add((qid, level))
        if pair.get("prompt") != by_id[qid]["messages"]:
            raise ValueError(f"{qid}: pair prompt does not match the training question")
        for side in ("chosen", "rejected"):
            trace = pair.get(side + "_trace") or {}
            if trace.get("prompt_messages", by_id[qid]["messages"]) != by_id[qid]["messages"]:
                raise ValueError(f"{qid}: {side} trace was generated from a different prompt")
            if not natural_trace(trace) or assistant(trace) != pair.get(side):
                raise ValueError(f"{qid}: {side} completion is incomplete or altered")
            if trace.get("question_id") != qid or trace.get("level") != level \
                    or trace.get("chat_template_kwargs") != pair.get("chat_template_kwargs"):
                raise ValueError(f"{qid}: {side} trace provenance mismatch")
        if pair.get("chosen") == pair.get("rejected"):
            raise ValueError(f"{qid}: identical preference completions cannot define a preference")
        chosen = grade_answer(by_id[qid], pair["chosen"]["content"], judge)
        rejected = grade_answer(by_id[qid], pair["rejected"]["content"], judge)
        if not is_correct(chosen):
            raise ValueError(f"{qid}: chosen completion is not verified correct")
        if pair.get("basis") == "correctness":
            if rejected["score"] is None or is_correct(rejected):
                raise ValueError(f"{qid}: rejected completion is not verified incorrect")
        elif pair.get("basis") == "shorter_correct":
            if not is_correct(rejected) or completion_tokens(pair["chosen_trace"]) >= completion_tokens(pair["rejected_trace"]):
                raise ValueError(f"{qid}: rejected completion is not a longer correct answer")
        else:
            raise ValueError(f"{qid}: unknown preference basis")
    levels = dict(Counter(pair["level"] for pair in pairs))
    if set(levels) != set(LEVELS) or len(set(levels.values())) != 1:
        raise ValueError("preference data must balance all four reasoning levels")
    return {"n_pairs": len(pairs), "levels": levels}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_args(parser)
    parser.add_argument("--samples", required=True)
    parser.add_argument("--judge")
    parser.add_argument("--judge-url", default="http://localhost:8010/v1")
    parser.add_argument("--min-length-ratio", type=float, default=1.2)
    args = parser.parse_args(argv)
    try:
        items, held, _ = data_inputs(args)
        samples = read_jsonl(args.samples)
        pairs, stats = build_pairs(items, samples, held, seed=args.seed, judge=make_judge(args, samples),
                                   min_length_ratio=args.min_length_ratio)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(pair, ensure_ascii=False) + "\n" for pair in pairs))
        Path(args.out + ".manifest.json").write_text(json.dumps(data_manifest(args, stats), indent=2) + "\n")
        print(json.dumps(stats, indent=2))
        return 0
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
