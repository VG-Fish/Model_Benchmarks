"""Generate, grade and select naturally completed course training traces.

The library and selection CLI require no GPU packages. The model server does generation;
the shared sweep grader decides correctness. See TRAINING.md for the complete workflow.
"""
from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import urllib.request

from sweep.grade import grade_answer, is_correct, load_eval
from sweep.judge import Judge, assert_not_under_test
from sweep.reasoning import load_budgets, request_extras
from sweep.registry import MODELS

LEVELS = ("off", "low", "medium", "high")


def completion_tokens(sample: dict) -> int:
    return sample["reasoning_tokens"] + sample["answer_tokens"]


def natural_trace(sample: dict) -> bool:
    """Conservative admission: absent completion evidence never means naturally finished."""
    counts = [sample.get("reasoning_tokens"), sample.get("answer_tokens")]
    if any(type(n) is not int or n < 0 for n in counts):
        return False
    reasoning = sample.get("reasoning_text") or ""
    answer = sample.get("answer_text") or ""
    if not isinstance(reasoning, str) or not isinstance(answer, str) or "<think>" in answer or "</think>" in answer:
        return False
    controls = sample.get("chat_template_kwargs") or {}
    if controls.get("enable_thinking") is not (sample.get("level") != "off"):
        return False
    if sample.get("level") == "off":
        if reasoning.strip() or counts[0]:
            return False
    elif not reasoning.strip() or not counts[0]:
        return False
    limit = sample.get("thinking_token_budget")
    if limit is not None and counts[0] >= limit - 2:
        return False
    return (sample.get("finish_reason") == "stop" and not sample.get("error")
            and sample.get("hit_budget") is False and sample.get("hit_cap") is False
            and not any(sample.get(k) for k in ("truncated", "budget_exhausted", "cap_exhausted"))
            and bool((sample.get("answer_text") or "").strip()))


def overlap_text(item: dict) -> str:
    """Use an explicit question-only field when retrieved context shares the user message."""
    if item.get("overlap_text"):
        return item["overlap_text"]
    users = [m["content"] for m in item["messages"] if m["role"] == "user"]
    return users[-1]


def check_disjoint(items, eval_items, *, semantic_encoder=None, semantic_threshold=0.88):
    """Refuse duplicate IDs, exact/fuzzy questions, and embedding-near paraphrases.

    The CLI supplies a CPU sentence encoder by default. Library callers that omit it get
    lexical screening only; this is deliberately reported in the data manifest.
    """
    if not 0 < semantic_threshold <= 1:
        raise ValueError("semantic threshold must be in (0, 1]")
    evaluation = {i["id"]: i for i in eval_items}
    stop = set("a an the is are was were what which how why can does do of for to by in from".split())

    def norm(item):
        return " ".join(re.findall(r"\w+", overlap_text(item).casefold()))

    etext = [(i["id"], norm(i)) for i in eval_items]
    for item in items:
        if item["id"] in evaluation:
            raise ValueError(f"eval overlap: shared question id {item['id']}")
        text = norm(item)
        words = set(text.split()) - stop
        for eid, other in etext:
            ow = set(other.split()) - stop
            similarity = len(words & ow) / max(1, len(words | ow))
            if text == other or similarity >= 0.75 or SequenceMatcher(None, text, other).ratio() >= 0.88:
                raise ValueError(f"lexical eval overlap: {item['id']} and {eid}")
    if semantic_encoder is not None and items and eval_items:
        vecs = semantic_encoder([overlap_text(i) for i in [*items, *eval_items]])
        if len(vecs) != len(items) + len(eval_items):
            raise ValueError("semantic encoder returned the wrong number of vectors")
        normalized = []
        dim = None
        for vec in vecs:
            if dim is None:
                dim = len(vec)
            norm_v = math.sqrt(sum(float(v) ** 2 for v in vec))
            if not dim or len(vec) != dim or not math.isfinite(norm_v) or norm_v == 0:
                raise ValueError("semantic encoder returned invalid vectors")
            normalized.append([float(v) / norm_v for v in vec])
        for i, item in enumerate(items):
            for j, held in enumerate(eval_items, start=len(items)):
                score = sum(a * b for a, b in zip(normalized[i], normalized[j]))
                if score >= semantic_threshold:
                    raise ValueError(f"semantic eval overlap: {item['id']} and {held['id']} ({score:.3f})")


def select_traces(items, samples, eval_items, *, seed=0, judge=None,
                  semantic_encoder=None, semantic_threshold=0.88):
    """Keep the shortest correct sample per question and level, balancing all four levels."""
    check_disjoint(items, eval_items, semantic_encoder=semantic_encoder,
                   semantic_threshold=semantic_threshold)
    by_id = {i["id"]: i for i in items}
    rejected = Counter()
    best = {}
    for sample in samples:
        key = (sample.get("question_id"), sample.get("level"))
        if key[0] not in by_id or key[1] not in LEVELS:
            rejected["unknown_question_or_level"] += 1
            continue
        if sample.get("prompt_messages", by_id[key[0]]["messages"]) != by_id[key[0]]["messages"]:
            raise ValueError(f"{key[0]}: trace was generated from a different prompt")
        if not natural_trace(sample):
            rejected["cut_or_incomplete"] += 1
            continue
        grade = grade_answer(by_id[key[0]], sample["answer_text"], judge)
        if not is_correct(grade):
            rejected["incorrect_or_ungraded"] += 1
            continue
        if key not in best or completion_tokens(sample) < completion_tokens(best[key][0]):
            best[key] = sample, grade
    by_level = {level: sorted((k for k in best if k[1] == level)) for level in LEVELS}
    n = min(map(len, by_level.values()))
    if not n:
        raise ValueError("no correct natural traces at one or more reasoning levels")
    selected = []
    rng = random.Random(seed)
    for level, keys in by_level.items():
        rng.shuffle(keys)
        for key in keys[:n]:
            sample, grade = best[key]
            assistant = {"role": "assistant", "content": sample["answer_text"]}
            if sample.get("reasoning_text"):
                assistant["reasoning_content"] = sample["reasoning_text"]
            selected.append({"id": f"{key[0]}:{level}", "question_id": key[0], "level": level,
                             "messages": by_id[key[0]]["messages"] + [assistant],
                             "chat_template_kwargs": sample["chat_template_kwargs"],
                             "grade": grade,
                             "trace": {"completion_tokens": completion_tokens(sample),
                                       "source_model": sample.get("source_model"),
                                       "sample": sample.get("sample")}})
    return selected, {"levels": {level: n for level in LEVELS}, "n_selected": len(selected),
                      "n_shortest_correct": len(best), "rejected": dict(rejected)}


def read_jsonl(path):
    with open(path) as stream:
        return [json.loads(line) for line in stream if line.strip()]


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def decode_response(response, *, level, extras):
    """Keep authoritative server token counts; never substitute chunk counts for tokens."""
    choice = response["choices"][0]
    message = choice["message"]
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    usage = response.get("usage") or {}
    counts = usage.get("completion_tokens_details") or {}
    nt = counts.get("reasoning_tokens")
    if level == "off" and not reasoning and nt is None:
        nt = 0
    nc = usage.get("completion_tokens")
    valid = type(nt) is int and type(nc) is int and 0 <= nt <= nc
    limit = extras.get("thinking_token_budget")
    return {"answer_text": message.get("content") or "", "reasoning_text": reasoning,
            "reasoning_tokens": nt if valid else None,
            "answer_tokens": nc - nt if valid else None,
            "finish_reason": choice.get("finish_reason"),
            "hit_budget": bool(valid and limit is not None and nt >= limit - 2),
            "hit_cap": bool(valid and limit is not None and nt >= limit - 2),
            "thinking_token_budget": limit,
            "error": "" if valid else "missing authoritative reasoning/completion token counts"}


def http_request(url, api_key=None, timeout=1800):
    def send(body):
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(url.rstrip("/") + "/chat/completions",
                                     json.dumps(body).encode(), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.load(response)
    return send


def collect_samples(items, *, model, served_model, out, budgets, samples=3, seed=0,
                    cap=4096, max_tokens=8192, sampling=None, request=None):
    """Append one row per question/level/sample; resume only the identical generation job.

    The request callable is the external HTTP boundary. Failed requests remain in the audit
    log and are retried on resume. Levels use the exact same controls as sweep evaluation.
    """
    if model not in ("ornith9b", "swift27b") or samples < 1 or max_tokens <= cap or cap < 1:
        raise ValueError("need Swift model, positive samples/cap and max_tokens greater than cap")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sampling = dict(sampling if sampling is not None else MODELS[model].card_sampling)
    if sampling.get("temperature", 0) <= 0:
        raise ValueError("trace sampling requires temperature > 0")
    config = {"items_sha256": fingerprint(items), "model": model, "served_model": served_model,
              "budgets": budgets, "samples": samples, "seed": seed, "cap": cap,
              "max_tokens": max_tokens, "sampling": sampling}
    manifest = out.with_suffix(out.suffix + ".generation.json")
    if manifest.exists():
        if json.loads(manifest.read_text()) != config:
            raise ValueError("resume refused: generation inputs/settings changed; use a fresh output")
    elif out.exists() and out.stat().st_size:
        raise ValueError("resume refused: existing samples have no generation manifest")
    else:
        manifest.write_text(json.dumps(config, indent=2) + "\n")
    done = {r["request_id"] for r in read_jsonl(out) if not r.get("error")} if out.exists() else set()
    written = errors = 0
    if request is None:
        raise ValueError("a generation HTTP request callable is required")
    with out.open("a") as stream:
        for item in items:
            for level in LEVELS:
                extras = request_extras(model, level, budgets, cap)
                for sample in range(samples):
                    body = {**sampling, **extras, "model": served_model, "messages": item["messages"],
                            "max_tokens": max_tokens, "seed": seed + sample, "stream": False}
                    request_id = fingerprint(body)
                    if request_id in done:
                        continue
                    row = {"request_id": request_id, "question_id": item["id"], "level": level,
                           "sample": sample, "source_model": served_model, "source_family": model,
                           "seed": seed + sample, "prompt_messages": item["messages"],
                           "chat_template_kwargs": extras["chat_template_kwargs"]}
                    try:
                        row.update(decode_response(request(body), level=level, extras=extras))
                    except (KeyError, TypeError, ValueError, OSError) as exc:
                        row.update(error=f"{type(exc).__name__}: {exc}")
                    errors += bool(row.get("error"))
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    written += 1
    return {"n_written": written, "n_errors": errors, "n_resumed": len(done)}


def semantic_encoder(model_name):
    """Load a sentence model on CPU, outside the serving/training environment if desired."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ValueError("semantic overlap check needs sentence-transformers; install it in the data "
                         "environment or explicitly use --lexical-only after manual review") from exc
    model = SentenceTransformer(model_name, device="cpu")
    return lambda texts: model.encode(texts, normalize_embeddings=True, show_progress_bar=False)


def add_data_args(parser):
    parser.add_argument("--items", required=True, help="training questions in evals/README.md schema")
    parser.add_argument("--eval", required=True, action="append", help="held-out eval/pilot/warmup JSONL; repeatable")
    parser.add_argument("--out", required=True)
    parser.add_argument("--semantic-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--semantic-threshold", type=float, default=0.88)
    parser.add_argument("--lexical-only", action="store_true",
                        help="use only lexical screening; requires manual paraphrase review")
    parser.add_argument("--seed", type=int, default=0)


def data_inputs(args):
    items = list(load_eval(args.items).values())
    eval_items = [item for path in args.eval for item in load_eval(path).values()]
    encoder = None if args.lexical_only else semantic_encoder(args.semantic_model)
    check_disjoint(items, eval_items, semantic_encoder=encoder,
                   semantic_threshold=args.semantic_threshold)
    return items, eval_items, encoder


def data_manifest(args, stats):
    return {**stats, "items_sha256": fingerprint(read_jsonl(args.items)),
            "eval_sha256": {p: fingerprint(read_jsonl(p)) for p in args.eval},
            "overlap_check": "lexical" if args.lexical_only else args.semantic_model,
            "semantic_threshold": args.semantic_threshold, "seed": args.seed}


def make_judge(args, samples):
    if not args.judge:
        return None
    judge = Judge(args.judge, args.judge_url, api_key=os.environ.get("JUDGE_API_KEY"))
    judge.probe()
    under_test = {m.hf_id for m in MODELS.values()}
    under_test.update(s.get("source_model") for s in samples if s.get("source_model"))
    assert_not_under_test(judge.identities(), under_test)
    return judge


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    collect = sub.add_parser("collect", help="generate all levels on a running vLLM server")
    add_data_args(collect)
    collect.add_argument("--model", required=True, choices=("ornith9b", "swift27b"))
    collect.add_argument("--served-model", required=True)
    collect.add_argument("--url", required=True, help="OpenAI-compatible base URL ending in /v1")
    collect.add_argument("--budgets", default=None)
    collect.add_argument("--samples", type=int, default=3)
    collect.add_argument("--cap", type=int, default=4096)
    collect.add_argument("--max-tokens", type=int, default=8192)
    select = sub.add_parser("select", help="grade and balance the shortest naturally correct traces")
    add_data_args(select)
    select.add_argument("--samples", required=True)
    select.add_argument("--judge")
    select.add_argument("--judge-url", default="http://localhost:8010/v1")
    args = parser.parse_args(argv)
    try:
        items, held, encoder = data_inputs(args)
        if args.command == "collect":
            stats = collect_samples(items, model=args.model, served_model=args.served_model,
                                    out=args.out, budgets=load_budgets(args.budgets), samples=args.samples,
                                    seed=args.seed, cap=args.cap, max_tokens=args.max_tokens,
                                    request=http_request(args.url, os.environ.get("OPENAI_API_KEY")))
        else:
            samples = read_jsonl(args.samples)
            selected, stats = select_traces(items, samples, held, seed=args.seed,
                                            judge=make_judge(args, samples))
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected))
        Path(args.out + ".manifest.json").write_text(json.dumps(data_manifest(args, stats), indent=2) + "\n")
        print(json.dumps(stats, indent=2))
        return 1 if stats.get("n_errors") else 0
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
