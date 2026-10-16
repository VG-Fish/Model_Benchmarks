"""Synthetic sweep results tree (per sweep/CONTRACTS.md) for frontier tests and chart previews.

    python -m sweep.tests.synth_results --out /tmp/synth/results [--questions 200] [--seed 7]

Writes 60 configs with plausible numbers: per-question grades from a probit model
(question difficulty + model/level/training ability + shared and per-answer noise),
records whose timings follow tokens / decode speed, run_meta, summary.json, stress
summaries with steps.csv, and mtpcheck runs. MTP variants of one checkpoint and level
share their answers (temperature 0), so they tie on accuracy by construction.

Deliberate edge cases, used by the tests:
- TWIN: ``ornith9b-nvfp4-qad.low.mtp2`` copies ``ornith9b-nvfp4-qlora.low.mtp2``'s answers
  with 3 extra correct ones and 3% more latency (ties on both latency axes).
- NO_STRESS: no stress ramp -> empty capacity cells.
- NO_GRADES: summary only -> accuracy falls back to the unpaired comparison.
- NO_SUMMARY: records + grades + run_meta only -> metrics computed from records.
- MULTI_RUN: an older eval run (all wrong), the real one, a later pilot run and a
  later empty eval directory (run in progress); only the real one may be used.
- MTPCHECK_ONLY: configs with an mtpcheck run and nothing else.
"""

from __future__ import annotations

import argparse
import csv
import json
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

LEVELS = ("off", "low", "medium", "high")
PUSH = ("distil", "lora64", "pref", "qad", "max")

MODELS = {
    "ornith9b": dict(ability=0.0, tok_s={"bf16": 24.0, "nvfp4": 34.0}, ttft=0.5,
                     think={"off": 0, "low": 260, "medium": 420, "high": 950},
                     weights={"bf16": 17.9, "nvfp4": 6.6}, kv_kib=64,
                     sat={"bf16": 32, "nvfp4": 64},
                     fmt_shift={"bf16": 0.0, "nvfp4": -0.12}),
    "swift27b": dict(ability=0.9, tok_s={"bf16": 8.5, "nvfp4": 13.0}, ttft=1.3,
                     think={"off": 0, "low": 320, "medium": 720, "high": 1500},
                     weights={"bf16": 53.8, "nvfp4": 17.6}, kv_kib=128,
                     sat={"bf16": 16, "nvfp4": 32},
                     fmt_shift={"bf16": 0.0, "nvfp4": -0.06}),
    "q36a3b": dict(ability=0.55, tok_s={"nvfp4": 45.0}, ttft=0.8,
                   think={"off": 0, "low": 600, "medium": 1100, "high": 1900},
                   weights={"nvfp4": 21.5}, kv_kib=48, sat={"nvfp4": 64}, fmt_shift={"nvfp4": 0.0}),
}
LEVEL_SHIFT = {"off": -1.0, "low": -0.25, "medium": 0.15, "high": 0.4}
# training: (ability shift, thinking-length factor)
TRAIN = {"base": (0.0, 1.0), "qlora": (0.25, 1.0), "distil": (0.45, 0.85),
         "lora64": (0.33, 1.0), "pref": (0.40, 0.7), "qad": (0.36, 1.0), "max": (0.62, 0.75)}
OPTION_SHIFT = {"tools": 0.25, "cap8k": 0.12, "bo3": 0.2}
MTP_SPEED = {0: 1.0, 1: 1.35, 2: 1.6, 3: 1.68}
MTP_ACCEPT = {0: None, 1: 1.82, 2: 2.47, 3: 2.88}

TWIN = ("ornith9b-nvfp4-qad.low.mtp2", "ornith9b-nvfp4-qlora.low.mtp2", 1.03, 3)
NO_STRESS = "q36a3b-nvfp4-base.high.mtp1"
NO_GRADES = "swift27b-bf16-base.off.mtp2"
NO_SUMMARY = "ornith9b-bf16-qlora.medium.mtp2"
MULTI_RUN = "ornith9b-bf16-base.low.mtp2"
MTPCHECK_ONLY = ("ornith9b-nvfp4-qlora.low.mtp1", "ornith9b-nvfp4-qlora.low.mtp3")
LATENCY_TARGET_S = 30.0


def config_ids() -> list[str]:
    ids = []
    for model in ("ornith9b", "swift27b"):
        for fmt in ("bf16", "nvfp4"):
            for train in ("base", "qlora"):
                ids += [f"{model}-{fmt}-{train}.{lv}.mtp2" for lv in LEVELS]
    ids += [f"ornith9b-nvfp4-qlora.{lv}.mtp0" for lv in LEVELS]
    ids += [f"swift27b-nvfp4-qlora.{lv}.mtp0" for lv in ("off", "high")]
    ids += [f"q36a3b-nvfp4-base.{lv}.mtp1" for lv in LEVELS]
    ids += [f"ornith9b-nvfp4-{t}.{lv}.mtp2" for t in PUSH for lv in ("low", "high")]
    ids += ["ornith9b-nvfp4-qlora.low.mtp2.tools", "ornith9b-nvfp4-qlora.high.mtp2.tools",
            "ornith9b-nvfp4-qlora.high.mtp2.cap8k", "ornith9b-nvfp4-qlora.low.mtp2.bo3",
            "ornith9b-nvfp4-qlora.medium.mtp2.bo3", "ornith9b-nvfp4-max.high.mtp2.tools"]
    ids += list(MTPCHECK_ONLY)
    return ids


def parts(cid: str) -> dict:
    p = cid.split(".")
    model, fmt, train = p[0].split("-")[:3]
    return dict(config_id=cid, ckpt_key=p[0], model=model, fmt=fmt, train=train, level=p[1],
                mtp_k=int(p[2][3:]), option=p[3] if len(p) > 3 else None)


def answer_key(cid: str) -> str:
    """Configs with the same answers at temperature 0: everything but the MTP depth."""
    p = cid.split(".")
    return ".".join(p[:2] + p[3:])


def _rng(*keys) -> np.random.Generator:
    return np.random.default_rng([zlib.crc32(str(k).encode()) for k in keys])


def _write_jsonl(path: Path, rows) -> None:
    with path.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def _stamp(base: datetime, minutes: float) -> str:
    return (base + timedelta(minutes=minutes)).strftime("%Y%m%dT%H%M%S")


class Synth:
    def __init__(self, n_questions: int = 200, seed: int = 7):
        self.n, self.seed = n_questions, seed
        g = np.random.default_rng(seed)
        self.qids = [f"q{i:03d}" for i in range(n_questions)]
        self.difficulty = g.normal(0.0, 1.4, n_questions)
        self.shared = g.normal(0.0, 1.0, n_questions)
        self.rubric = (np.arange(n_questions) % 5) == 4

    def ability(self, p: dict) -> float:
        m = MODELS[p["model"]]
        a = m["ability"] + m["fmt_shift"][p["fmt"]] + LEVEL_SHIFT[p["level"]] + TRAIN[p["train"]][0]
        if p["option"]:
            a += OPTION_SHIFT[p["option"]] * (1.0 if p["level"] != "off" else 0.5)
        return a

    def scores(self, cid: str) -> np.ndarray:
        key = TWIN[1] if cid == TWIN[0] else cid
        p = parts(key)
        own = _rng(self.seed, "ans", answer_key(key)).normal(0.0, 1.0, self.n)
        margin = self.ability(p) + 0.35 - self.difficulty + 0.9 * (0.55 * self.shared + 0.835 * own)
        s = (margin > 0).astype(float)
        s[self.rubric] = np.clip(np.round((margin[self.rubric] + 1.5) / 3 * 4) / 4, 0, 1)
        if cid == TWIN[0]:
            wrong = np.flatnonzero(s == 0)[: TWIN[3]]
            s[wrong] = 1.0
        return s

    def records(self, cid: str) -> list[dict]:
        p = parts(cid)
        m = MODELS[p["model"]]
        key = TWIN[1] if cid == TWIN[0] else cid
        tok = _rng(self.seed, "tok", answer_key(key))  # same answers -> same token counts
        jit = _rng(self.seed, "jit", cid)
        cap = 8192 if p["option"] == "cap8k" else 4096
        think_mean = m["think"][p["level"]] * TRAIN[p["train"]][1] * (1.35 if p["option"] == "cap8k" else 1)
        think = np.zeros(self.n) if think_mean == 0 else np.minimum(
            cap, tok.lognormal(np.log(think_mean) - 0.18, 0.6, self.n)).round()
        answer = tok.lognormal(np.log(260), 0.35, self.n).round()
        tok_s = m["tok_s"][p["fmt"]] * MTP_SPEED[p["mtp_k"]] * (0.72 if p["option"] == "bo3" else 1)
        ttft = jit.lognormal(np.log(m["ttft"] * 1.5), 0.3, self.n)
        n_tools = jit.poisson(1.4, self.n) if p["option"] == "tools" else np.zeros(self.n, int)
        rtts = [jit.lognormal(np.log(0.35), 0.4, k) for k in n_tools]
        tool_time = np.array([r.sum() + 0.6 * len(r) for r in rtts])
        total = ttft + (think + answer) / tok_s * jit.lognormal(0, 0.08, self.n) + tool_time
        if cid == TWIN[0]:
            total *= TWIN[2]
        ttfa = ttft + think / tok_s
        mech = "off" if p["level"] == "off" else ("effort" if p["model"] == "swift27b" else "budget")
        out = []
        for i, q in enumerate(self.qids):
            out.append({
                "config_id": cid, "question_id": q, "kind": "eval", "level": p["level"],
                "mechanism": mech, "budget_tokens": None if mech != "budget" else int(think_mean or 0),
                "cap_tokens": cap, "temperature": 0.0, "seed": 0, "concurrency": 8,
                "ttft_s": round(float(ttft[i]), 3), "ttfa_s": round(float(ttfa[i]), 3),
                "total_s": round(float(total[i]), 3), "reasoning_tokens": int(think[i]),
                "answer_tokens": int(answer[i]), "finish_reason": "stop",
                "hit_cap": bool(think[i] >= cap), "answer_text": "synthetic", "reasoning_text": "",
                "tool_calls": [{"tool": "calculator", "args": {}, "rtt_s": round(float(r), 3), "ok": True}
                               for r in rtts[i]],
                "tool_time_s": round(float(tool_time[i]), 3),
                "n_samples": 3 if p["option"] == "bo3" else 1, "error": None,
            })
        return out

    def memory(self, cid: str, think_p90: float) -> float:
        p = parts(cid)
        m = MODELS[p["model"]]
        per_student = (3000 + think_p90 + 300) * m["kv_kib"] / 2**20 * (3 if p["option"] == "bo3" else 1)
        return m["weights"][p["fmt"]] + 1.2 + (0.6 if p["mtp_k"] else 0) + 8 * per_student

    def capacity(self, cid: str, p90_8: float, think_p90: float) -> tuple[int, str]:
        p = parts(cid)
        m = MODELS[p["model"]]
        per_student = (3000 + think_p90 + 300) * m["kv_kib"] / 2**20 * (3 if p["option"] == "bo3" else 1)
        c_kv = int((0.85 * 121.6 - m["weights"][p["fmt"]] - 3) / per_student)

        def p90(c):
            return p90_8 * (c / 8) ** (0.6 if c >= 8 else 0.35)

        c_lat = 0
        while c_lat < 512 and p90(c_lat + 1) <= LATENCY_TARGET_S:
            c_lat += 1
        sat = m["sat"][p["fmt"]]
        if min(c_lat, c_kv) >= sat:
            return sat, "saturated"
        return (c_lat, "latency") if c_lat <= c_kv else (c_kv, "preempt")


def write_synthetic_results(root: Path | str, n_questions: int = 200, seed: int = 7) -> list[str]:
    """Write the tree under ``root`` (the ``results`` directory). Returns the config ids."""
    root = Path(root)
    syn = Synth(n_questions, seed)
    base = datetime(2026, 10, 20, 8, 0, tzinfo=timezone.utc)
    ids = config_ids()
    for k, cid in enumerate(ids):
        p = parts(cid)
        run_root = root / "runs" / cid
        t0 = 30 * k
        if p["mtp_k"] > 0:
            mc = run_root / f"mtpcheck-{_stamp(base, t0 - 10)}"
            mc.mkdir(parents=True, exist_ok=True)
            agree = 1.0 if (k % 7) else 0.98
            (mc / "summary.json").write_text(json.dumps({"n": 50, "exact_match_vs_mtp0": agree}))
        if cid in MTPCHECK_ONLY:
            continue
        recs = syn.records(cid)
        scores = syn.scores(cid)
        total = np.array([r["total_s"] for r in recs])
        think = np.array([r["reasoning_tokens"] for r in recs])
        think_p90 = float(np.percentile(think, 90))
        mem = round(syn.memory(cid, think_p90), 2)
        accept = MTP_ACCEPT[p["mtp_k"]]
        if accept:
            accept = round(accept * float(_rng(seed, "acc", cid).uniform(0.95, 1.03)), 3)
        summary = {
            "eval_score": round(float(scores.mean()), 4), "n": n_questions,
            "p50_ttft_s": float(np.percentile([r["ttft_s"] for r in recs], 50)),
            "p90_ttft_s": float(np.percentile([r["ttft_s"] for r in recs], 90)),
            "p50_ttfa_s": float(np.percentile([r["ttfa_s"] for r in recs], 50)),
            "p90_ttfa_s": float(np.percentile([r["ttfa_s"] for r in recs], 90)),
            "p50_total_s": float(np.percentile(total, 50)),
            "p90_total_s": float(np.percentile(total, 90)),
            "think_mean": float(think.mean()), "think_p90": think_p90,
            "cap_hit_rate": float(np.mean([r["hit_cap"] for r in recs])),
            "mtp_mean_accept_len": accept,
            "tool_calls_per_q": float(np.mean([len(r["tool_calls"]) for r in recs])),
            "tool_time_s_mean": float(np.mean([r["tool_time_s"] for r in recs])),
            "serving_mem_gib": mem,
        }
        meta = {**p, "checkpoint": f"/scratch/rowdy/gopal21/gb10_sweep/ckpts/{p['ckpt_key']}",
                "served_flags": ["--no-enable-prefix-caching"], "vllm_version": "0.30.0",
                "node": f"gb10-0{k % 4 + 1}", "start": _stamp(base, t0), "end": _stamp(base, t0 + 25),
                "mtp_mean_accept_len": accept, "serving_mem_gib": mem}
        grades = [{"question_id": q, "score": float(s), "method": "rubric" if syn.rubric[i] else "exact",
                   "detail": ""} for i, (q, s) in enumerate(zip(syn.qids, scores))]

        if cid == MULTI_RUN:  # an older, all-wrong run, plus later runs that must be ignored
            old = run_root / f"eval-{_stamp(base, t0 - 600)}"
            old.mkdir(parents=True, exist_ok=True)
            (old / "summary.json").write_text(json.dumps({**summary, "eval_score": 0.0}))
            _write_jsonl(old / "grades.jsonl", [{**g, "score": 0.0} for g in grades])
            (run_root / f"pilot-{_stamp(base, t0 + 60)}").mkdir(parents=True, exist_ok=True)
            _write_jsonl(run_root / f"pilot-{_stamp(base, t0 + 60)}" / "grades.jsonl",
                         [{**g, "score": 0.0} for g in grades])
            (run_root / f"eval-{_stamp(base, t0 + 120)}").mkdir(parents=True, exist_ok=True)

        run = run_root / f"eval-{_stamp(base, t0)}"
        run.mkdir(parents=True, exist_ok=True)
        _write_jsonl(run / "records.jsonl", recs)
        (run / "run_meta.json").write_text(json.dumps(meta))
        if cid != NO_GRADES:
            _write_jsonl(run / "grades.jsonl", grades)
        if cid != NO_SUMMARY:
            (run / "summary.json").write_text(json.dumps(summary))

        if cid == NO_STRESS:
            continue
        max_students, rule = syn.capacity(cid, summary["p90_total_s"], think_p90)
        sdir = root / "stress" / cid / _stamp(base, t0 + 40)
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "summary.json").write_text(json.dumps(
            {"max_students": max_students, "end_rule": rule, "latency_target_s": LATENCY_TARGET_S}))
        with (sdir / "steps.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["students", "passed", "fail_rule"])
            c = 1
            while c <= max_students:
                w.writerow([c, 1, ""])
                c *= 2
            if max_students and c // 2 != max_students:
                w.writerow([max_students, 1, ""])
            if rule in ("latency", "preempt"):
                w.writerow([max_students + 1, 0, rule])
    return ids


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Write a synthetic sweep results tree.")
    ap.add_argument("--out", required=True, help="results directory to create")
    ap.add_argument("--questions", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)
    ids = write_synthetic_results(args.out, args.questions, args.seed)
    print(f"wrote {len(ids)} configs under {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
