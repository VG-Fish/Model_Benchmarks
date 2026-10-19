"""Build ``results/frontier.csv``: one row per sweep configuration, with Pareto layers.

Usage::

    python -m sweep.frontier --results results [--latency-target 30] [--out results/frontier.csv]

Inputs (see ``sweep/CONTRACTS.md``)
-----------------------------------
* ``results/runs/<config_id>/eval-<stamp>/``: ``summary.json``, ``grades.jsonl``,
  ``records.jsonl``, ``run_meta.json``. The latest completed eval at 8 students and
  the wanted sampling is used: temperature-0 (``"greedy"``) runs by default, so the
  model-card confirmation re-runs of frontier picks never replace grid runs; a ``bo3``
  config, card-sampled by definition, takes its latest run whatever the sampling.
  ``exact_match_vs_mtp0`` falls back to the latest ``mtpcheck-<stamp>`` run.
* ``results/stress/<config_id>/<stamp>/summary.json`` (``steps.csv`` as a fallback),
  restricted to completed closed-loop ramps at the requested latency target.

Missing metrics leave empty cells. Different eval sets, scored question coverage,
sampling protocols or judge settings raise an error instead of producing a mixed chart.
Per-question scores come from ``grades.jsonl`` scored as ``summarize_run.py`` scores
them (failed requests and missing grades count 0; explicit null grades are excluded; seeds average per
question); ``eval_score`` is their mean, so it matches ``summary.json``, whose
``eval_score`` is used only when there are no grades. Current runs without per-question
grades remain unranked, as do MTP runs without full matching agreement. Every other metric comes from
``summary.json`` first (``p50_/p90_{ttft,ttfa,total}_s``, ``think_mean``, ...), then
from ``records.jsonl`` / ``run_meta.json``.
Card-sampled MTP confirmations inherit a current greedy decoding qualification with the same
checkpoint and workload settings; stochastic samples are never compared for exact agreement.

Dominance with noise
--------------------
Each frontier has two axes: eval score (higher is better) and x = p90 time to the full
answer at 8 students (latency, lower is better), max students (capacity, higher is
better) or serving memory (memory, lower is better).

* Accuracy: paired bootstrap over the same scored question set (paired by
  ``question_id``), 10,000 resamples, fixed seed, 95% percentile interval of the mean
  score difference. One config beats the other only when the interval excludes zero
  (and agrees in sign with the observed difference); otherwise they tie. All configs
  share one resample matrix per question count, so every bootstrap is a matrix
  product, and only pairs whose result can change a dominance verdict are bootstrapped.
  Legacy imports without per-question grades fall back to an unpaired normal
  approximation (needs ``n``), or to a plain comparison when ``n`` is unknown too.
* Latency and memory tie when the larger value is less than 5% above the smaller.
  Max students tie when the larger is at most 10% above the smaller.
* ``j`` dominates ``i`` when ``j`` beats ``i`` outside the tie band on one axis and
  ties or beats it on the other.

Layers when ties are not transitive
-----------------------------------
With tie bands, "ties or beats" is not transitive (a ~ b and b ~ c while a beats c),
so dominance is not transitive either: c can be dominated by b alone while b is
dominated by a. Dominance is still antisymmetric (two configs never dominate each
other), but a longer cycle a > b > c > a cannot be ruled out, because the paired
bootstrap's tie band differs from pair to pair. Layers are therefore defined on the
dominance graph itself, without assuming transitivity:

1. Collapse each dominance cycle (strongly connected component) into one block; its
   members are treated as mutually tied and share a layer.
2. Peel the acyclic block graph: layer 1 = blocks that no config outside the block
   dominates; remove them, repeat.

So a config's layer is 1 + the deepest layer among the configs that dominate it (the
longest dominance chain above it), even when the top of that chain does not dominate
it directly. Without cycles this is plain non-dominated sorting ("the frontier, then
the frontier of what remains"), and the result does not depend on row order.

Deployed configuration: the most accurate layer-1 config on the latency frontier whose
p90 is under the latency target (ties: lower p90, then config id).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

N_BOOT = 10_000
BOOT_SEED = 20261015
CI_LEVEL = 0.95
DEFAULT_LATENCY_TARGET_S = 30.0
REFERENCE_STUDENTS = 8

MODELS = ("ornith9b", "swift27b", "q36a3b")
LEVELS = ("off", "low", "medium", "high")
SERVING_OPTIONS = ("tools", "cap8k", "bo3")
PUSH_TRAINS = ("distil", "lora64", "pref", "qad", "max")


@dataclass(frozen=True)
class Frontier:
    name: str
    column: str
    higher_is_better: bool
    tie_band: float
    inclusive: bool  # True: a ratio exactly at the band still ties ("within 10%")
    axis_label: str


FRONTIERS: dict[str, Frontier] = {
    "latency": Frontier("latency", "p90_total_s", False, 0.05, False,
                        "p90 time to the full answer at 8 students (s)"),
    "capacity": Frontier("capacity", "max_students", True, 0.10, True,
                         "Max students under the latency target"),
    "memory": Frontier("memory", "serving_mem_gib", False, 0.05, False,
                       "Serving memory (GiB)"),
}

ID_COLUMNS = ["config_id", "model", "ckpt_key", "fmt", "train", "level", "mechanism",
              "mtp_k", "option"]
METRIC_COLUMNS = [
    "eval_score", "n_questions",
    "p90_total_s", "p50_total_s", "p90_ttft_s", "p90_ttfa_s",
    "max_students", "stress_end_rule", "serving_mem_gib",
    "layer_latency", "layer_capacity", "layer_memory",
    "think_mean", "think_p90", "cap_hit_rate",
    "mtp_mean_accept_len", "tool_calls_per_q", "tool_time_s_mean",
    "exact_match_vs_mtp0", "deployed", "eval_run", "stress_run",
]
CSV_COLUMNS = ID_COLUMNS + METRIC_COLUMNS


# --------------------------------------------------------------------------- parsing

def parse_config_id(config_id: str) -> dict[str, Any]:
    """Split ``<model>-<fmt>-<train>[-suffix].<level>.mtp<k>[.<option>]`` into parts."""
    out: dict[str, Any] = {"config_id": config_id, "model": None, "ckpt_key": None,
                           "fmt": None, "train": None, "level": None, "mtp_k": None,
                           "option": None}
    parts = config_id.split(".")
    ckpt = parts[0]
    out["ckpt_key"] = ckpt or None
    bits = ckpt.split("-")
    for key, value in zip(("model", "fmt", "train"), bits):
        out[key] = value or None
    if len(parts) > 1:
        out["level"] = parts[1] or None
    if len(parts) > 2 and parts[2].startswith("mtp") and parts[2][3:].isdigit():
        out["mtp_k"] = int(parts[2][3:])
    if len(parts) > 3:
        out["option"] = ".".join(parts[3:]) or None
    return out


def derive_mechanism(model: str | None, level: str | None) -> str | None:
    if level is None:
        return None
    if level == "off":
        return "off"
    return "effort" if model == "swift27b" else "budget"


def _num(value: Any) -> float | None:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    if isinstance(value, str):
        try:
            v = float(value)
        except ValueError:
            return None
        return v if math.isfinite(v) else None
    return None


def _first_num(*values: Any) -> float | None:
    for value in values:
        v = _num(value)
        if v is not None:
            return v
    return None


def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _iter_jsonl(path: Path) -> Iterable[dict]:
    try:
        fh = path.open()
    except OSError:
        return
    with fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if isinstance(obj, dict):
                yield obj


def _first_jsonl(path: Path) -> dict | None:
    return next(iter(_iter_jsonl(path)), None)


_UNGRADED = object()


def question_scores(run: Path, n_records: int | None = None) -> dict[str, float] | None:
    """Per-question scores of one run, scored the way ``summarize_run.py`` scores it.

    Each record gets the grade for its (question_id, seed), else for its question_id.
    A grade with ``score: null`` (ungraded: judge off, or the judge failed) is left out,
    as the grader specifies; a record with no grade at all (missing, bad) counts as 0.
    A question asked under several seeds scores the mean over them; a question with no
    scored record is absent, so paired comparisons use questions scored in both runs.
    ``records.jsonl`` is only read when the grades do not already cover ``n_records`` records.
    """
    by_key: dict[tuple[str, Any], Any] = {}
    for g in _iter_jsonl(run / "grades.jsonl"):
        if g.get("question_id") is not None:
            raw = g.get("score")  # Explicit JSON null = ungraded; missing/bad score = 0.
            by_key[(str(g["question_id"]), g.get("seed"))] = (
                _UNGRADED if "score" in g and raw is None else (_num(raw) or 0.0))
    if not by_key:
        return None
    records = [r for r in _iter_jsonl(run / "records.jsonl") if r.get("question_id") is not None]
    keys = [(str(r["question_id"]), r.get("seed")) for r in records] or list(by_key)
    errors = {(str(r["question_id"]), r.get("seed")) for r in records if r.get("error")}
    per_q: dict[str, list[float]] = {}
    for qid, seed in keys:
        if (qid, seed) in errors:
            per_q.setdefault(qid, []).append(0.0)
            continue
        key = (qid, seed) if (qid, seed) in by_key else (qid, None)
        score = by_key.get(key)
        if score is _UNGRADED:
            continue  # ungraded: excluded, not a wrong answer
        per_q.setdefault(qid, []).append(0.0 if score is None else min(1.0, max(0.0, score)))
    return {q: float(np.mean(v)) for q, v in per_q.items()}


def _stat(summary: dict, field_name: str, stat: str) -> float | None:
    """Look up e.g. p90 of total_s under the key spellings a summary might use."""
    for key in (f"{stat}_{field_name}", f"{field_name}_{stat}"):
        if key in summary:
            return _num(summary[key])
    for outer, inner in ((field_name, stat), (stat, field_name)):
        nested = summary.get(outer)
        if isinstance(nested, dict) and inner in nested:
            return _num(nested[inner])
    return None


def _percentile(values: Sequence[float], q: float) -> float | None:
    vals = [v for v in values if v is not None]
    return float(np.percentile(vals, q)) if vals else None


def _mean(values: Sequence[float]) -> float | None:
    vals = [v for v in values if v is not None]
    return float(np.mean(vals)) if vals else None


def _latest_dir(parent: Path, prefix: str, wanted: Sequence[str]) -> Path | None:
    """Latest ``<prefix><stamp>`` directory under ``parent`` holding any ``wanted`` file."""
    if not parent.is_dir():
        return None
    dirs = sorted((p for p in parent.iterdir() if p.is_dir() and p.name.startswith(prefix)),
                  key=lambda p: p.name)
    for d in reversed(dirs):
        if any((d / name).is_file() for name in wanted):
            return d
    return None


RUN_FILES = ("summary.json", "grades.jsonl", "records.jsonl")


# --------------------------------------------------------------------------- loading

def _run_sampling(run: Path) -> str | None:
    for name in ("run_meta.json", "summary.json"):
        value = (_read_json(run / name) or {}).get("sampling")
        if isinstance(value, str):
            return value
    return None


def latest_eval_run(run_root: Path, sampling: str = "greedy", option: str | None = None) -> Path | None:
    """Latest eval run with data, restricted to ``sampling`` (``"any"`` = no filter).
    Runs that do not say how they sampled count as greedy; bo3 takes any sampling."""
    if not run_root.is_dir():
        return None
    runs = sorted((p for p in run_root.iterdir() if p.is_dir() and p.name.startswith("eval-")),
                  key=lambda p: p.name, reverse=True)
    for run in runs:
        if not any((run / name).is_file() for name in RUN_FILES):
            continue
        meta = _read_json(run / "run_meta.json") or {}
        summary = _read_json(run / "summary.json") or {}
        complete = meta.get("complete", summary.get("complete"))
        if complete is False or (meta and complete is None and not any(
                meta.get(k) for k in ("end", "end_utc", "ended", "end_time", "finished"))):
            continue
        first = _first_jsonl(run / "records.jsonl") or {}
        concurrency = meta.get("concurrency", summary.get("concurrency", first.get("concurrency")))
        if concurrency is not None and concurrency != REFERENCE_STUDENTS:
            continue
        if sampling == "any" or option == "bo3" or (_run_sampling(run) or "greedy") == sampling:
            return run
    return None


def _proof_flags(meta: dict, *, ignore_mtp: bool = False) -> tuple | None:
    """Remove transport addresses; an MTP-0 comparison also removes the verified draft flag."""
    flags = meta.get("served_flags")
    if flags is None:
        return None  # Direct endpoint runs can lack server-side command telemetry on both sides.
    if not isinstance(flags, list) or any(not isinstance(flag, str) for flag in flags):
        raise ValueError("invalid served flags")
    result, i, saw_spec = [], 0, False
    while i < len(flags):
        flag = flags[i]
        if flag in ("--host", "--port"):
            if i + 1 >= len(flags):
                raise ValueError("missing transport flag value")
            i += 2
            continue
        if flag.startswith(("--host=", "--port=")):
            i += 1
            continue
        if flag == "--speculative-config" or flag.startswith("--speculative-config="):
            if flag == "--speculative-config":
                if i + 1 >= len(flags):
                    raise ValueError("missing speculative config")
                config = json.loads(flags[i + 1])
                i += 2
            else:
                config = json.loads(flag.split("=", 1)[1])
                i += 1
            if (saw_spec or not isinstance(config, dict) or config.get("method") != "mtp"
                    or config.get("num_speculative_tokens") != meta.get("k")):
                raise ValueError("served speculative config differs from run metadata")
            saw_spec = True
            if not ignore_mtp:
                result.extend(("--speculative-config", json.dumps(config, sort_keys=True)))
            continue
        result.append(flag)
        i += 1
    if bool(meta.get("k")) != saw_spec:
        raise ValueError("served flags do not establish this MTP depth")
    return tuple(result)


def _same_proof_settings(left: dict, right: dict, *, ignore_mtp: bool = False) -> bool:
    """Bind qualification to inputs and decoding settings, allowing sampling/seed changes."""
    fields = ("concurrency", "budget_tokens", "cap_tokens", "max_model_len", "answer_max_tokens",
              "limit_tokens_sent", "request_extras", "checkpoint_path", "vllm_version", "n_samples",
              "context_tokens", "context_sha256", "retrieval_sha256")
    if any(left.get(field) != right.get(field) for field in fields):
        return False
    a = left.get("eval_sha256") or left.get("eval_sha256_16")
    b = right.get("eval_sha256") or right.get("eval_sha256_16")
    if not isinstance(a, str) or not isinstance(b, str) or not a or not b:
        return False
    prefix_length = min(len(a), len(b))
    if a[:prefix_length] != b[:prefix_length]:
        return False
    return _proof_flags(left, ignore_mtp=ignore_mtp) == _proof_flags(right, ignore_mtp=ignore_mtp)


def _confirmation_agreement(results: Path, config_id: str, meta: dict) -> dict:
    """Recompute the greedy proof; a stochastic confirmation carries its qualification forward."""
    from sweep.mtp_check import compare, latest_run

    try:
        proof = latest_run(config_id, results_root=results)
        if proof is None or meta.get("config_id") != config_id:
            return {}
        proof_meta = _read_json(proof / "run_meta.json") or {}
        parts = config_id.split(".")
        depth = int(parts[2].removeprefix("mtp"))
        if meta.get("k") != depth or proof_meta.get("k") != depth:
            return {}
        parts[2] = "mtp0"
        reference_id = ".".join(parts)
        kinds = tuple(dict.fromkeys((proof_meta.get("kind", "mtpcheck"), "mtpcheck", "eval")))
        reference = latest_run(reference_id, kinds=kinds, results_root=results)
        if reference is None:
            return {}
        reference_meta = _read_json(reference / "run_meta.json") or {}
        if reference_meta.get("k") != 0:
            return {}
        for expected, data in ((config_id, proof_meta), (reference_id, reference_meta)):
            params = data.get("sampling_params")
            if (data.get("config_id") != expected or data.get("sampling") != "greedy"
                    or not isinstance(params, dict) or params.get("temperature") != 0
                    or data.get("n_errors", 0)):
                return {}
        if (not _same_proof_settings(meta, proof_meta)
                or not _same_proof_settings(proof_meta, reference_meta, ignore_mtp=True)):
            return {}
        return compare(proof, reference)
    except (SystemExit, ValueError, KeyError, IndexError, TypeError, OSError):
        return {}


def load_config(results: Path, config_id: str,
                sampling: str = "greedy", latency_target_s: float = DEFAULT_LATENCY_TARGET_S
                ) -> tuple[dict[str, Any], dict[str, float] | None]:
    """One frontier row (CSV columns) plus the per-question scores of its eval run."""
    row: dict[str, Any] = {c: None for c in CSV_COLUMNS}
    row.update(parse_config_id(config_id))
    run_root = results / "runs" / config_id
    ev = latest_eval_run(run_root, sampling, row["option"])
    scores: dict[str, float] | None = None
    summary: dict = {}
    meta: dict = {}
    records: list[dict] | None = None

    def recs() -> list[dict]:
        nonlocal records
        if records is None:
            records = list(_iter_jsonl(ev / "records.jsonl")) if ev else []
        return records

    if ev is not None:
        row["eval_run"] = ev.name
        summary = _read_json(ev / "summary.json") or {}
        meta = _read_json(ev / "run_meta.json") or {}
        scores = question_scores(ev, _num(summary.get("n")))

    for key in ("model", "fmt", "train", "level", "option"):
        if row[key] is None and isinstance(meta.get(key), str):
            row[key] = meta[key]
    k = _first_num(meta.get("mtp_k"), meta.get("k"), summary.get("k"))
    if row["mtp_k"] is None and k is not None:
        row["mtp_k"] = int(k)

    # Mechanism: what the harness recorded, else what the plan prescribes.
    mech = None
    for run in (ev, _latest_dir(run_root, "mtpcheck-", RUN_FILES)):
        if run is not None and mech is None:
            first = _first_jsonl(run / "records.jsonl") or {}
            mech = first.get("mechanism") if isinstance(first.get("mechanism"), str) else None
    if mech is None and isinstance(meta.get("mechanism"), str):
        mech = meta["mechanism"]
    row["mechanism"] = mech or derive_mechanism(row["model"], row["level"])

    if ev is not None:
        row["eval_score"] = ((float(np.mean(list(scores.values()))) if scores else None)
                             if scores is not None else _num(summary.get("eval_score")))
        n = len(scores) if scores is not None else _num(meta.get("n_questions"))
        if n is None:
            n = len({r.get("question_id") for r in recs() if r.get("question_id") is not None}) or _num(summary.get("n"))
        if n is None:
            n = len(scores) if scores else (len(recs()) or None)
        row["n_questions"] = int(n) if n is not None else None

        def timing(field_name: str, stat: str) -> float | None:
            v = _stat(summary, field_name, stat)
            if v is None:
                v = _percentile([_num(r.get(field_name)) for r in recs() if not r.get("error")], float(stat[1:]))
            return v

        row["p90_total_s"] = timing("total_s", "p90")
        row["p50_total_s"] = timing("total_s", "p50")
        row["p90_ttft_s"] = timing("ttft_s", "p90")
        row["p90_ttfa_s"] = timing("ttfa_s", "p90")

        think = summary.get("think_mean")
        row["think_mean"] = (_num(think) if think is not None
                             else _mean([_num(r.get("reasoning_tokens")) for r in recs()]))
        think90 = summary.get("think_p90")
        row["think_p90"] = (_num(think90) if think90 is not None
                            else _percentile([_num(r.get("reasoning_tokens")) for r in recs()], 90))
        cap = summary.get("cap_hit_rate")
        row["cap_hit_rate"] = (_num(cap) if cap is not None
                               else _mean([_num(r.get("hit_cap")) for r in recs()]))
        tcq = summary.get("tool_calls_per_q")
        row["tool_calls_per_q"] = (_num(tcq) if tcq is not None else _mean(
            [float(len(r["tool_calls"])) if isinstance(r.get("tool_calls"), list) else None
             for r in recs()]))
        tts = summary.get("tool_time_s_mean")
        row["tool_time_s_mean"] = (_num(tts) if tts is not None
                                   else _mean([_num(r.get("tool_time_s")) for r in recs()]))
        row["mtp_mean_accept_len"] = _first_num(summary.get("mtp_mean_accept_len"),
                                                meta.get("mtp_mean_accept_len"))
        row["serving_mem_gib"] = _first_num(summary.get("serving_mem_gib"),
                                            meta.get("serving_mem_gib"))
        row["exact_match_vs_mtp0"] = _num(summary.get("exact_match_vs_mtp0"))

    if row["exact_match_vs_mtp0"] is None:
        check = _latest_dir(run_root, "mtpcheck-", ("summary.json",))
        if check is not None:
            row["exact_match_vs_mtp0"] = _num(
                (_read_json(check / "summary.json") or {}).get("exact_match_vs_mtp0"))

    row["_rankable"] = not ("complete" in meta and scores is None)
    if row["mtp_k"] and row["option"] != "bo3":
        agreement = row["exact_match_vs_mtp0"]
        is_card = ev is not None and _run_sampling(ev) == "card"
        if is_card:
            checked = _confirmation_agreement(results, config_id, meta)
            row["_rankable"] &= bool(checked.get("all_match"))
            row["exact_match_vs_mtp0"] = checked.get("exact_match_vs_mtp0")
        else:
            if agreement is not None and agreement != 1.0:
                row["_rankable"] = False
        # Greedy full evals still validate their own complete question-by-question output.
        if ev is not None and "complete" in meta and not is_card:
            from sweep.mtp_check import check_run
            try:
                checked = check_run(ev, write=False, results_root=results)
            except (SystemExit, ValueError, KeyError, OSError):
                checked = {}
            row["_rankable"] &= bool(checked.get("all_match"))
            row["exact_match_vs_mtp0"] = checked.get("exact_match_vs_mtp0", agreement)

    st = latest_stress_run(results / "stress" / config_id, latency_target_s,
                           "card" if row["option"] == "bo3" else (_run_sampling(ev) if ev else sampling),
                           3 if row["option"] == "bo3" else 1, meta)
    if st is not None:
        row["stress_run"] = st.name
        ssum = _read_json(st / "summary.json") or {}
        ms = _num(ssum.get("max_students"))
        if ms is None:
            ms = _max_passed_students(st / "steps.csv")
        row["max_students"] = int(ms) if ms is not None else None
        rule = ssum.get("end_rule")
        row["stress_end_rule"] = rule if isinstance(rule, str) else None

    return row, scores


def latest_stress_run(root: Path, latency_target_s: float, sampling: str | None,
                      n_samples: int, eval_meta: dict) -> Path | None:
    """Capacity belongs to a completed ramp with the same workload and latency target."""
    if not root.is_dir():
        return None
    for run in sorted((p for p in root.iterdir() if p.is_dir()), reverse=True):
        summary = _read_json(run / "summary.json") or {}
        meta = {**(_read_json(run / "run_meta.json") or {}), **summary}
        if not summary and not (run / "steps.csv").exists():
            continue
        if meta.get("complete") is False or meta.get("arrival", "closed") != "closed" or meta.get("context_tokens"):
            continue
        target = _num(meta.get("latency_target_s"))
        if target is not None and not math.isclose(target, latency_target_s):
            continue
        if sampling not in (None, "any") and meta.get("sampling", sampling) != sampling:
            continue
        if meta.get("n_samples", n_samples) != n_samples:
            continue
        fingerprint = meta.get("eval_sha256") or meta.get("eval_sha256_16")
        eval_fingerprint = eval_meta.get("eval_sha256") or eval_meta.get("eval_sha256_16")
        if fingerprint and eval_fingerprint and str(fingerprint)[:16] != str(eval_fingerprint)[:16]:
            continue
        return run
    return None


def _max_passed_students(path: Path) -> float | None:
    try:
        with path.open(newline="") as fh:
            rows = list(csv.DictReader(fh))
    except OSError:
        return None
    passed = [_num(r.get("students")) for r in rows
              if str(r.get("passed", "")).strip().lower() in ("1", "true", "yes")]
    passed = [p for p in passed if p is not None]
    return max(passed) if passed else None


def discover_configs(results: Path) -> list[str]:
    ids: set[str] = set()
    for sub in ("runs", "stress"):
        root = results / sub
        if root.is_dir():
            ids.update(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    return sorted(ids)


# --------------------------------------------------------------------------- accuracy

class AccuracyComparer:
    """Noise-aware accuracy comparisons between configs, bootstrapped on demand.

    ``result(i, j)`` is +1 when i is more accurate than j outside the 95% interval,
    -1 when less accurate, 0 for a tie. ``observed[i, j]`` is the observed paired mean
    difference (i minus j), NaN when either config has no score.
    """

    def __init__(self, scores: Sequence[dict[str, float] | None],
                 point: Sequence[float | None], n: Sequence[int | None],
                 n_boot: int = N_BOOT, seed: int = BOOT_SEED, ci: float = CI_LEVEL):
        self.size = len(scores)
        self.scores = list(scores)
        self.point = np.array([np.nan if p is None else p for p in point], dtype=float)
        self.n = list(n)
        self.n_boot, self.seed = n_boot, seed
        self.q_lo, self.q_hi = 50 * (1 - ci), 100 - 50 * (1 - ci)
        self._weights: dict[int, np.ndarray] = {}
        self._cache: dict[tuple[int, int], int] = {}
        self.n_bootstrapped = 0

        # Configs answering exactly the same questions share one score matrix.
        groups: dict[tuple[str, ...], list[int]] = {}
        for i, sc in enumerate(self.scores):
            if sc:
                groups.setdefault(tuple(sorted(sc)), []).append(i)
        self.group = np.full(self.size, -1)
        self.slot = np.full(self.size, -1)
        self._qids: list[tuple[str, ...]] = []
        self._mat: list[np.ndarray] = []
        self._boot: list[np.ndarray | None] = []
        for g, (qids, members) in enumerate(groups.items()):
            self._qids.append(qids)
            self._mat.append(np.array([[self.scores[i][q] for q in qids] for i in members]))
            self._boot.append(None)
            for s, i in enumerate(members):
                self.group[i], self.slot[i] = g, s

        obs = self.point[:, None] - self.point[None, :]
        for g, members in enumerate(groups.values()):
            means = self._mat[g].mean(axis=1)
            obs[np.ix_(members, members)] = means[:, None] - means[None, :]
        if len(groups) > 1:  # pairs across groups: mean difference on shared questions
            scored = [i for i in range(self.size) if self.group[i] >= 0]
            for a in scored:
                for b in scored:
                    if a < b and self.group[a] != self.group[b]:
                        shared = self._shared(a, b)
                        if shared:
                            d = float(np.mean([self.scores[a][q] - self.scores[b][q]
                                               for q in shared]))
                            obs[a, b], obs[b, a] = d, -d
        self.observed = obs
        self.comparable = np.ones((self.size, self.size), dtype=bool)
        for a in range(self.size):
            for b in range(a):
                if self.scores[a] is not None and self.scores[b] is not None:
                    same_questions = bool(self.scores[a]) and set(self.scores[a]) == set(self.scores[b])
                    self.comparable[a, b] = self.comparable[b, a] = same_questions

    def _shared(self, a: int, b: int) -> list[str]:
        return sorted(set(self.scores[a]) & set(self.scores[b]))

    def weights(self, n: int) -> np.ndarray:
        """(n_boot, n) resample weights: count of each question in a resample / n."""
        if n not in self._weights:
            rng = np.random.default_rng([self.seed, n])
            idx = rng.integers(0, n, size=(self.n_boot, n))
            flat = (idx + n * np.arange(self.n_boot)[:, None]).ravel()
            counts = np.bincount(flat, minlength=self.n_boot * n).reshape(self.n_boot, n)
            self._weights[n] = counts / n
        return self._weights[n]

    def _group_boot(self, g: int) -> np.ndarray:
        if self._boot[g] is None:  # (members, n_boot) resampled means
            mat = self._mat[g]
            self._boot[g] = mat @ self.weights(mat.shape[1]).T
        return self._boot[g]

    def _verdict(self, d: float, lo: float, hi: float) -> int:
        if d > 0 and lo > 0:
            return 1
        if d < 0 and hi < 0:
            return -1
        return 0

    def _fallback(self, a: int, b: int, d: float) -> int:
        """No paired data: unpaired normal approximation, or a plain comparison."""
        pa, pb, na, nb = self.point[a], self.point[b], self.n[a], self.n[b]
        if not na or not nb:
            return int(np.sign(d))
        var = (np.clip(pa, 0, 1) * (1 - np.clip(pa, 0, 1)) / na
               + np.clip(pb, 0, 1) * (1 - np.clip(pb, 0, 1)) / nb)
        z = 1.959963984540054
        return int(np.sign(d)) if abs(d) > z * math.sqrt(var) else 0

    def ensure(self, pairs: Iterable[tuple[int, int]]) -> None:
        """Compute (and cache) the verdict for each pair not seen before."""
        same: list[tuple[int, int]] = []
        for a, b in pairs:
            if a == b or (a, b) in self._cache:
                continue
            d = self.observed[a, b]
            if not np.isfinite(d) or d == 0:
                verdict = 0
            elif self.group[a] >= 0 and self.group[a] == self.group[b]:
                same.append((a, b))
                self._cache[(a, b)] = self._cache[(b, a)] = 0  # placeholder, set below
                continue
            elif self.group[a] >= 0 and self.group[b] >= 0 and self._shared(a, b):
                shared = self._shared(a, b)
                diff = np.array([self.scores[a][q] - self.scores[b][q] for q in shared])
                boot = self.weights(len(shared)) @ diff
                lo, hi = np.percentile(boot, [self.q_lo, self.q_hi])
                self.n_bootstrapped += 1
                verdict = self._verdict(d, lo, hi)
            else:
                verdict = self._fallback(a, b, d)
            self._cache[(a, b)], self._cache[(b, a)] = verdict, -verdict
        chunk = max(1, 4_000_000 // max(1, self.n_boot))
        by_group: dict[int, list[tuple[int, int]]] = {}
        for a, b in same:
            by_group.setdefault(int(self.group[a]), []).append((a, b))
        for g, plist in by_group.items():
            boot = self._group_boot(g)
            for start in range(0, len(plist), chunk):
                part = plist[start:start + chunk]
                sa = self.slot[[a for a, _ in part]]
                sb = self.slot[[b for _, b in part]]
                lo, hi = np.percentile(boot[sa] - boot[sb], [self.q_lo, self.q_hi], axis=1)
                self.n_bootstrapped += len(part)
                for (a, b), l, h in zip(part, lo, hi):
                    v = self._verdict(self.observed[a, b], l, h)
                    self._cache[(a, b)], self._cache[(b, a)] = v, -v

    def result(self, a: int, b: int) -> int:
        if a == b:
            return 0
        if (a, b) not in self._cache:
            self.ensure([(a, b)])
        return self._cache[(a, b)]


# --------------------------------------------------------------------------- dominance

def x_compare(values: np.ndarray, fr: Frontier) -> np.ndarray:
    """``xc[i, j]``: +1 when i beats j on this axis outside the tie band, -1 when it
    loses, 0 for a tie (or when either value is missing)."""
    v = np.asarray(values, dtype=float)
    a, b = v[:, None], v[None, :]
    hi, lo = np.maximum(a, b), np.minimum(a, b)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(hi == lo, 1.0, np.where(lo > 0, hi / lo, np.inf))
    tie = (ratio <= 1 + fr.tie_band + 1e-9) if fr.inclusive else (ratio < 1 + fr.tie_band - 1e-12)
    better = (a > b) if fr.higher_is_better else (a < b)
    xc = np.where(tie, 0, np.where(better, 1, -1))
    missing = ~np.isfinite(v)
    xc[missing, :] = 0
    xc[:, missing] = 0
    return xc


def dominance_matrix(x: np.ndarray, score: np.ndarray, fr: Frontier,
                     acc: AccuracyComparer) -> np.ndarray:
    """``dom[j, i]`` is True when config j dominates config i on this frontier.

    Configs missing either axis dominate nothing and are dominated by nothing.
    Only pairs whose bootstrap result can change the verdict are bootstrapped:
    j beating i on x dominates unless j is significantly *less* accurate, which needs
    a bootstrap only when j's observed score is lower; j tying on x dominates only
    when significantly *more* accurate, which needs one only when j's observed score
    is higher.
    """
    size = len(x)
    elig = np.isfinite(np.asarray(x, float)) & np.isfinite(np.asarray(score, float))
    both = elig[:, None] & elig[None, :]
    both &= acc.comparable
    np.fill_diagonal(both, False)
    xc = x_compare(x, fr)
    obs = acc.observed
    need_a = both & (xc == 1) & (obs < 0)   # j faster, observed less accurate
    need_b = both & (xc == 0) & (obs > 0)   # x tie, j observed more accurate
    acc.ensure(zip(*np.nonzero(need_a | need_b)))
    res = np.zeros((size, size), dtype=int)
    for j, i in zip(*np.nonzero(need_a | need_b)):
        res[j, i] = acc.result(int(j), int(i))
    dom = both & (xc == 1) & ((obs >= 0) | (res >= 0))
    dom |= both & (xc == 0) & (obs > 0) & (res == 1)
    return dom


def pareto_layers(dom: np.ndarray) -> np.ndarray:
    """Layer of each node of a dominance graph (``dom[j, i]``: j dominates i).

    Cycles (strongly connected components) collapse into one block sharing a layer;
    the block graph is then peeled: layer 1 = blocks no outside config dominates.
    """
    n = dom.shape[0]
    if n == 0:
        return np.zeros(0, dtype=int)
    adj = np.array(dom, dtype=bool)
    np.fill_diagonal(adj, False)
    reach = adj.copy()
    for k in range(n):  # transitive closure (Warshall); n is a few hundred at most
        reach |= reach[:, k:k + 1] & reach[k:k + 1, :]
    same = (reach & reach.T) | np.eye(n, dtype=bool)
    block = np.full(n, -1)
    nb = 0
    for i in range(n):
        if block[i] < 0:
            block[same[i]] = nb
            nb += 1
    bdom = np.zeros((nb, nb), dtype=bool)
    js, is_ = np.nonzero(adj)
    bdom[block[js], block[is_]] = True
    np.fill_diagonal(bdom, False)
    layer = np.zeros(nb, dtype=int)
    remaining = np.ones(nb, dtype=bool)
    level = 0
    while remaining.any():
        level += 1
        free = remaining & ~bdom[remaining].any(axis=0)
        layer[free] = level
        remaining &= ~free
    return layer[block]


# --------------------------------------------------------------------------- analysis

@dataclass
class Analysis:
    rows: list[dict[str, Any]]
    acc: AccuracyComparer
    dom: dict[str, np.ndarray]
    latency_target_s: float
    deployed: int | None = None
    index: dict[str, int] = field(default_factory=dict)

    def values(self, column: str) -> np.ndarray:
        return np.array([np.nan if r[column] is None else float(r[column]) for r in self.rows])

    def layers(self, frontier: str, members: Sequence[int] | None = None) -> dict[int, int]:
        """Layers on ``frontier`` computed over ``members`` only (default: every config
        with both axes). Pairwise dominance is the same; only the peeling changes."""
        fr = FRONTIERS[frontier]
        ok = np.isfinite(self.values(fr.column)) & np.isfinite(self.values("eval_score"))
        ok &= np.array([r.get("_rankable", True) for r in self.rows], dtype=bool)
        idx = [i for i in (range(len(self.rows)) if members is None else members) if ok[i]]
        lay = pareto_layers(self.dom[frontier][np.ix_(idx, idx)])
        return {i: int(l) for i, l in zip(idx, lay)}


def choose_deployed(rows: Sequence[dict], latency_layers: dict[int, int],
                    target_s: float) -> int | None:
    picks = [i for i, layer in latency_layers.items()
             if layer == 1 and rows[i]["p90_total_s"] is not None
             and rows[i]["p90_total_s"] < target_s]
    if not picks:
        return None
    return min(picks, key=lambda i: (-rows[i]["eval_score"], rows[i]["p90_total_s"],
                                     rows[i]["config_id"]))


def analyse(results: Path | str, latency_target_s: float = DEFAULT_LATENCY_TARGET_S,
            n_boot: int = N_BOOT, seed: int = BOOT_SEED, sampling: str = "greedy") -> Analysis:
    results = Path(results)
    rows, scores = [], []
    for cid in discover_configs(results):
        row, sc = load_config(results, cid, sampling, latency_target_s)
        rows.append(row)
        scores.append(sc)
    _validate_cohort(results, rows, scores)
    acc = AccuracyComparer(scores, [r["eval_score"] for r in rows],
                           [r["n_questions"] for r in rows], n_boot=n_boot, seed=seed)
    an = Analysis(rows=rows, acc=acc, dom={}, latency_target_s=latency_target_s,
                  index={r["config_id"]: i for i, r in enumerate(rows)})
    score = an.values("eval_score")
    for name, fr in FRONTIERS.items():
        an.dom[name] = dominance_matrix(an.values(fr.column), score, fr, acc)
        rankable = np.array([r.get("_rankable", True) for r in rows], dtype=bool)
        an.dom[name] &= rankable[:, None] & rankable[None, :]
        for i, layer in an.layers(name).items():
            rows[i][f"layer_{name}"] = layer
    an.deployed = choose_deployed(rows, an.layers("latency"), latency_target_s)
    for i, r in enumerate(rows):
        r["deployed"] = int(i == an.deployed)
    return an


def _validate_cohort(results: Path, rows: Sequence[dict], scores: Sequence[dict | None]) -> None:
    """A chart must describe one eval set and one grading/sampling protocol."""
    cohorts: dict[str, set[str]] = {}
    for row, sc in zip(rows, scores):
        if row["eval_run"] is None:
            continue
        run = results / "runs" / row["config_id"] / row["eval_run"]
        meta = _read_json(run / "run_meta.json") or {}
        grading = _read_json(run / "grades_meta.json") or {}
        graded_hash = grading.get("eval_sha256")
        if grading.get("eval_sha256_mismatch") or (graded_hash and any(
                expected and str(graded_hash)[:length] != str(expected)
                for expected, length in ((meta.get("eval_sha256"), 64),
                                         (meta.get("eval_sha256_16"), 16)))):
            raise ValueError(f"{run}: eval fingerprint mismatch between measured run and grades")
        full_hash = grading.get("eval_sha256") or meta.get("eval_sha256")
        # Older harnesses stored only the first 16 hex characters.
        fingerprint = full_hash or meta.get("eval_sha256_16")
        fields = {"eval": str(fingerprint)[:16] if fingerprint else None,
                  "judge": grading.get("judge", meta.get("judge")) or "off",
                  "judge_weights": grading.get("judge_served_root"),
                  "rules": grading.get("rules_version"),
                  "judge_prompt": grading.get("judge_prompt_version"),
                  "scored_questions": json.dumps(sorted(sc)) if sc else None,
                  "sampling": None if row["option"] == "bo3" else _run_sampling(run)}
        for name, value in fields.items():
            if value is not None:
                cohorts.setdefault(name, set()).add(str(value))
    mismatches = {key: (sorted(values) if key != "scored_questions" else ["different scored question sets"])
                  for key, values in cohorts.items() if len(values) > 1}
    if mismatches:
        raise ValueError(f"frontier runs are not a comparable cohort: {mismatches}")


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return format(value, ".6g")
    return str(value)


def write_csv(an: Analysis, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(CSV_COLUMNS)
        for r in an.rows:
            writer.writerow([_fmt(r[c]) for c in CSV_COLUMNS])
    return path


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", default="results", help="results directory (default: results)")
    ap.add_argument("--latency-target", type=float, default=DEFAULT_LATENCY_TARGET_S,
                    help="p90 latency target in seconds for the deployed pick (default: 30)")
    ap.add_argument("--out", default=None, help="output CSV (default: <results>/frontier.csv)")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=BOOT_SEED)
    ap.add_argument("--sampling", choices=("greedy", "card", "any"), default="greedy",
                    help="which eval runs to use (default greedy = the temperature-0 grid)")
    args = ap.parse_args(argv)
    results = Path(args.results)
    an = analyse(results, args.latency_target, n_boot=args.n_boot, seed=args.seed,
                 sampling=args.sampling)
    out = write_csv(an, args.out or results / "frontier.csv")
    print(f"{len(an.rows)} configs -> {out}  ({an.acc.n_bootstrapped} pairs bootstrapped)")
    for name in FRONTIERS:
        front = [r["config_id"] for r in an.rows if r[f"layer_{name}"] == 1]
        print(f"  {name:8s} frontier ({len(front)}): {', '.join(front)}")
    dep = an.rows[an.deployed]["config_id"] if an.deployed is not None else "none"
    print(f"  deployed (p90 < {args.latency_target:g} s): {dep}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
