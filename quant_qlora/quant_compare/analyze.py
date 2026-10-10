#!/usr/bin/env python3
"""Compare results/baseline.json with results/quant.json and write
results/summary.md (tables, samples, serve commands) and results/side_by_side.md (all answers).

Usage: python analyze.py [--a baseline] [--b quant]   (stdlib only; runs anywhere)
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import statistics
from pathlib import Path

from checks import normalise, run_checks

HERE = Path(__file__).parent
RES = HERE / "results"
CATS = ["concept", "numeric", "troubleshooting", "code", "long_context"]


# In every numeric item the student's own answer is wrong, so the right move is to say so and
# (per the system prompt) give the correct value. Heuristic verdict classifier on the first
# ~400 characters, used only to explain numeric failures; see the samples for ground truth.
REJECT = re.compile(r"\b(not (quite )?(correct|right)|incorrect|isn'?t (quite )?(correct|right)|not quite|"
                    r"forg[oe]t\w*|mistake\w*|miss(ed|ing)|off by|wrong|close,? but|almost)\b", re.I)
CONFIRM = re.compile(r"\b((is|looks|that'?s|that is|you are|you're|you've got it|got it) (exactly |absolutely |completely |spot on )?"
                     r"(correct|right)|correct!|well done|spot on|perfect)\b", re.I)


def numeric_outcome(answer: str, check_pass: bool) -> str:
    if check_pass:
        return "gives correct value"
    head = normalise(answer)[:400]
    if REJECT.search(head):
        return "says it's wrong, withholds value"
    if CONFIRM.search(head):
        return "wrongly confirms student's wrong answer"
    return "unclear"


def pct(xs: list[float], q: float) -> float | None:
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def fmt(x, nd=2, unit=""):
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return f"{x:,.{nd}f}{unit}"
    return f"{x}{unit}"


def words(s: str) -> list[str]:
    return re.findall(r"\S+", s)


def similarity(a: str, b: str) -> dict:
    wa, wb = words(a), words(b)
    ratio = difflib.SequenceMatcher(None, wa, wb, autojunk=False).ratio() if (wa or wb) else 1.0
    prefix = 0
    for x, y in zip(wa, wb):
        if x != y:
            break
        prefix += 1
    return {"exact": " ".join(wa) == " ".join(wb), "word_ratio": ratio,
            "common_prefix_words": prefix, "prefix_frac": prefix / max(1, max(len(wa), len(wb)))}


def load(variant: str) -> dict:
    return json.loads((RES / f"{variant}.json").read_text())


def seq_records(r: dict) -> dict[str, dict]:
    return {x["id"]: x for x in r["client"]["phases"]["sequential"]["requests"] if x}


def lat_stats(recs: list[dict]) -> dict:
    g = lambda k: [x.get(k) for x in recs if x.get(k) is not None]  # noqa: E731
    return {
        "n": len(recs),
        "ttft_med": pct(g("ttft_s"), 50), "ttft_p90": pct(g("ttft_s"), 90),
        "e2e_med": pct(g("e2e_s"), 50), "e2e_p90": pct(g("e2e_s"), 90),
        "out_med": pct(g("completion_tokens"), 50),
        "out_mean": statistics.mean(g("completion_tokens")) if g("completion_tokens") else None,
        "dec_med": pct(g("decode_tok_s"), 50), "dec_p10": pct(g("decode_tok_s"), 10),
        "dec_p90": pct(g("decode_tok_s"), 90),
        "n_length_cap": sum(1 for x in recs if x.get("finish_reason") == "length"),
    }


def mem_rows(r: dict) -> dict:
    log = r.get("vllm_log", {})
    ms = r.get("mem_sampler", {})
    cm = r.get("cuda_meminfo", {}) or {}
    before, ready, after = (cm.get(k) or {} for k in ("before", "ready", "after"))
    cuda_delta_ready = (before.get("cuda_free_gib") - ready.get("cuda_free_gib")) \
        if before.get("cuda_free_gib") is not None and ready.get("cuda_free_gib") is not None else None
    cuda_delta_after = (before.get("cuda_free_gib") - after.get("cuda_free_gib")) \
        if before.get("cuda_free_gib") is not None and after.get("cuda_free_gib") is not None else None
    return {
        "weights_gib": (log.get("model_loading") or {}).get("weights_gib"),
        "weights_load_s": (log.get("model_loading") or {}).get("load_s"),
        "kv_reserved_gib": (log.get("kv_reserved") or {}).get("kv_reserved_gib")
        or (log.get("available_kv") or {}).get("gib"),
        "kv_tokens": (log.get("kv_tokens") or {}).get("tokens"),
        "max_conc_8k": (log.get("max_concurrency") or {}).get("x"),
        "graph_gib": (log.get("graph_capture") or {}).get("gib"),
        "graph_s": (log.get("graph_capture") or {}).get("s"),
        "compile_s": (log.get("torch_compile") or {}).get("s"),
        "init_engine_s": (log.get("init_engine") or {}).get("s"),
        "initial_free_gib": (log.get("kv_reserved") or {}).get("initial_free_gib"),
        "cuda_delta_ready": cuda_delta_ready, "cuda_delta_after": cuda_delta_after,
        "foot_ready": ms.get("footprint_at_ready_gib"), "foot_peak_startup": ms.get("footprint_peak_startup_gib"),
        "foot_peak_bench": ms.get("footprint_peak_bench_gib"), "foot_peak": ms.get("footprint_peak_gib"),
        "idle_used": ms.get("sys_used_idle_gib"), "rss_ready": ms.get("vllm_rss_at_ready_gib"),
        "rss_peak": ms.get("vllm_rss_peak_gib"), "page_cache_peak": ms.get("page_cache_peak_gib"),
        "smi_peak_mib": ms.get("smi_apps_peak_mib"), "smi_raw": ms.get("smi_raw_examples"),
        "smi_ready_gib": (ms.get("smi_apps_at_ready_mib") or 0) / 1024 or None,
        "smi_peak_gib": (ms.get("smi_apps_peak_mib") or 0) / 1024 or None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="baseline")
    ap.add_argument("--b", default="quant")
    args = ap.parse_args()
    A, B = load(args.a), load(args.b)
    items = [json.loads(l) for l in (HERE / "eval_set.jsonl").read_text().splitlines() if l.strip()]
    sa, sb = seq_records(A), seq_records(B)

    # ---- per-item checks and agreement ----
    rows = []
    for it in items:
        ra, rb = sa.get(it["id"], {}), sb.get(it["id"], {})
        ca = run_checks(ra.get("answer", ""), it["checks"]) if ra else {"pass": None}
        cb = run_checks(rb.get("answer", ""), it["checks"]) if rb else {"pass": None}
        sim = similarity(ra.get("answer", ""), rb.get("answer", ""))
        rows.append({"id": it["id"], "cat": it["category"], "a": ra, "b": rb, "ca": ca, "cb": cb, "sim": sim,
                     "user": it["messages"][-1]["content"], "checks": it["checks"]})
    (RES / "checks.json").write_text(json.dumps(
        [{"id": r["id"], "category": r["cat"], args.a: r["ca"], args.b: r["cb"], "agreement": r["sim"]} for r in rows],
        indent=1, ensure_ascii=False))

    def acc(key, cat=None):
        sel = [r for r in rows if cat is None or r["cat"] == cat]
        return sum(1 for r in sel if r[key].get("pass")), len(sel)

    la, lb = lat_stats(list(sa.values())), lat_stats(list(sb.values()))
    ma, mb = mem_rows(A), mem_rows(B)
    da, db = A.get("disk") or {}, B.get("disk") or {}
    exact = sum(r["sim"]["exact"] for r in rows)
    mean_ratio = statistics.mean(r["sim"]["word_ratio"] for r in rows)
    med_ratio = pct([r["sim"]["word_ratio"] for r in rows], 50)
    mean_prefix = statistics.mean(r["sim"]["prefix_frac"] for r in rows)
    both = sum(1 for r in rows if r["ca"].get("pass") and r["cb"].get("pass"))
    only_a = [r for r in rows if r["ca"].get("pass") and not r["cb"].get("pass")]
    only_b = [r for r in rows if r["cb"].get("pass") and not r["ca"].get("pass")]
    neither = [r for r in rows if not r["ca"].get("pass") and not r["cb"].get("pass")]

    def conc(R):
        ph = R["client"]["phases"]
        out = {}
        for k, v in ph.items():
            c = v["concurrency"]
            reqs = [x for x in v["requests"] if x and "error" not in x]
            out[c] = {"agg": v["agg_output_tok_s"], "rps": v["requests_per_s"], "wall": v["wall_s"],
                      "ttft_med": pct([x["ttft_s"] for x in reqs], 50),
                      "e2e_med": pct([x["e2e_s"] for x in reqs], 50),
                      "dec_med": pct([x["decode_tok_s"] for x in reqs if x.get("decode_tok_s")], 50),
                      "answers": {x["id"]: x.get("answer", "") for x in reqs}}
        return out
    cA, cB = conc(A), conc(B)

    def ratio(x, y, nd=2):
        return f"{y / x:.{nd}f}x" if x and y else "n/a"

    na, nb = args.a, args.b
    L = []
    L.append(f"# Quantization comparison: `{A['model']}` vs `{B['model']}`\n")
    L.append(f"Hardware: 1x NVIDIA GB10 (sm_121, 128 GB unified LPDDR5X, ~273 GB/s), nodes {A.get('node')} / {B.get('node')}; "
             f"vLLM 0.30.0 in the team container; Slurm jobs {A.get('job_id')} ({na}) and {B.get('job_id')} ({nb}).\n")
    L.append(f"Eval set: `eval_set.jsonl`, {len(items)} prompts ({', '.join(f'{c} {sum(1 for r in rows if r['cat']==c)}' for c in CATS)}). "
             "Generation identical for both: same chat template (byte-identical in both checkpoints), greedy "
             f"(temperature 0, top_p 1, seed 0), max_tokens {A['client'].get('max_tokens')}, max-model-len 8192, thinking off.\n")

    L.append("## Headline comparison\n")
    L.append(f"| metric | {na} (bf16) | {nb} (QAT W4A16) | {nb}/{na} |")
    L.append("|---|---|---|---|")
    add = lambda name, x, y, nd=2, unit="", r=True: L.append(  # noqa: E731
        f"| {name} | {fmt(x, nd, unit)} | {fmt(y, nd, unit)} | {ratio(x, y) if r else ''} |")
    add("checkpoint on disk, safetensors (GB)", da.get("weights_gb"), db.get("weights_gb"))
    add("cold startup, launch -> /health OK (s)", A["startup"]["launch_to_health_s"], B["startup"]["launch_to_health_s"], 1)
    add("  of which weight loading (s, vLLM log)", ma["weights_load_s"], mb["weights_load_s"], 1)
    add("weights in memory (GiB, vLLM 'Model loading took')", ma["weights_gib"], mb["weights_gib"])
    add("KV cache allocated (GiB, fixed by --kv-cache-memory-bytes)", ma["kv_reserved_gib"], mb["kv_reserved_gib"], 2, "", False)
    add("KV cache capacity (tokens, vLLM log)", ma["kv_tokens"], mb["kv_tokens"], 0)
    add("footprint when ready (GiB, node MemAvailable drop)", ma["foot_ready"], mb["foot_ready"])
    add("peak footprint, whole run (GiB, node MemAvailable drop)", ma["foot_peak"], mb["foot_peak"])
    add("GPU memory of vLLM process when ready (GiB, nvidia-smi compute-apps)", ma["smi_ready_gib"], mb["smi_ready_gib"])
    add("cudaMemGetInfo free-memory drop, before -> ready (GiB; counts page cache)", ma["cuda_delta_ready"], mb["cuda_delta_ready"])
    add("TTFT median (s), concurrency 1", la["ttft_med"], lb["ttft_med"], 3)
    add("TTFT p90 (s)", la["ttft_p90"], lb["ttft_p90"], 3)
    add("end-to-end latency median (s)", la["e2e_med"], lb["e2e_med"], 1)
    add("end-to-end latency p90 (s)", la["e2e_p90"], lb["e2e_p90"], 1)
    add("decode tok/s median, concurrency 1", la["dec_med"], lb["dec_med"], 2)
    add("decode tok/s p90", la["dec_p90"], lb["dec_p90"], 2)
    add("output tokens, mean per answer", la["out_mean"], lb["out_mean"], 0)
    for c in sorted(set(cA) | set(cB)):
        add(f"aggregate output tok/s at concurrency {c}", (cA.get(c) or {}).get("agg"), (cB.get(c) or {}).get("agg"), 1)
    a_ok, n = acc("ca")
    b_ok, _ = acc("cb")
    L.append(f"| auto-check accuracy | {a_ok}/{n} | {b_ok}/{n} | |")
    L.append(f"| answers identical to baseline (exact, whitespace-normalised) | | {exact}/{n} | |")
    L.append(f"| word-level similarity to baseline (difflib ratio, mean / median) | | {mean_ratio:.2f} / {med_ratio:.2f} | |")
    L.append(f"| identical leading words before first divergence (mean fraction) | | {mean_prefix:.2f} | |")
    L.append(f"| check outcome agreement (both pass / only {na} / only {nb} / neither) | | {both} / {len(only_a)} / {len(only_b)} / {len(neither)} | |")
    L.append("")

    L.append("## Per category (sequential, concurrency 1)\n")
    L.append(f"| category | n | TTFT med/p90 (s) {na} | TTFT med/p90 (s) {nb} | e2e med/p90 (s) {na} | e2e med/p90 (s) {nb} | decode tok/s med {na} | decode tok/s med {nb} | accuracy {na} | accuracy {nb} | mean similarity |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for c in CATS:
        ra_ = [sa[r["id"]] for r in rows if r["cat"] == c and r["id"] in sa]
        rb_ = [sb[r["id"]] for r in rows if r["cat"] == c and r["id"] in sb]
        xa, xb = lat_stats(ra_), lat_stats(rb_)
        ok_a, nn = acc("ca", c)
        ok_b, _ = acc("cb", c)
        msim = statistics.mean(r["sim"]["word_ratio"] for r in rows if r["cat"] == c)
        L.append(f"| {c} | {nn} | {fmt(xa['ttft_med'],3)} / {fmt(xa['ttft_p90'],3)} | {fmt(xb['ttft_med'],3)} / {fmt(xb['ttft_p90'],3)} | "
                 f"{fmt(xa['e2e_med'],1)} / {fmt(xa['e2e_p90'],1)} | {fmt(xb['e2e_med'],1)} / {fmt(xb['e2e_p90'],1)} | "
                 f"{fmt(xa['dec_med'])} | {fmt(xb['dec_med'])} | {ok_a}/{nn} | {ok_b}/{nn} | {msim:.2f} |")
    L.append("\n### Numeric items: what the TA did\n")
    L.append("In all six numeric prompts the student's own answer is wrong. The auto-check only passes when the correct value appears; this table splits the failures with a regex verdict heuristic (first ~400 characters).\n")
    outcomes = ["gives correct value", "says it's wrong, withholds value", "wrongly confirms student's wrong answer", "unclear"]
    L.append(f"| outcome | {na} | {nb} |")
    L.append("|---|---|---|")
    num_rows = [r for r in rows if r["cat"] == "numeric"]
    for r in num_rows:
        r["out_a"] = numeric_outcome(r["a"].get("answer", ""), bool(r["ca"].get("pass")))
        r["out_b"] = numeric_outcome(r["b"].get("answer", ""), bool(r["cb"].get("pass")))
    for o in outcomes:
        L.append(f"| {o} | {sum(r['out_a'] == o for r in num_rows)} | {sum(r['out_b'] == o for r in num_rows)} |")
    L.append("")
    L.append(f"| item | {na} | {nb} |")
    L.append("|---|---|---|")
    for r in num_rows:
        L.append(f"| {r['id']} | {r['out_a']} | {r['out_b']} |")
    L.append(f"\nAnswers that hit the {A['client'].get('max_tokens')}-token cap: {na} {la['n_length_cap']}, {nb} {lb['n_length_cap']}. "
             "p90 over 3-6 items per category is close to the max; treat it as indicative.\n")

    L.append("## Concurrency check (same 24 prompts, N requests in flight)\n")
    L.append(f"| concurrency | {na} agg out tok/s | {nb} agg out tok/s | {na} req/s | {nb} req/s | {na} median TTFT (s) | {nb} median TTFT (s) | {na} median per-request decode tok/s | {nb} median per-request decode tok/s | {na} wall (s) | {nb} wall (s) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for c in sorted(set(cA) | set(cB)):
        x, y = cA.get(c, {}), cB.get(c, {})
        L.append(f"| {c} | {fmt(x.get('agg'),1)} | {fmt(y.get('agg'),1)} | {fmt(x.get('rps'),3)} | {fmt(y.get('rps'),3)} | "
                 f"{fmt(x.get('ttft_med'),3)} | {fmt(y.get('ttft_med'),3)} | {fmt(x.get('dec_med'))} | {fmt(y.get('dec_med'))} | "
                 f"{fmt(x.get('wall'),0)} | {fmt(y.get('wall'),0)} |")
    sk = A["client"].get("skipped_phases", []) + B["client"].get("skipped_phases", [])
    if sk:
        L.append(f"\nSkipped phases (time budget): {sk}")
    for name, cc, s in ((na, cA, sa), (nb, cB, sb)):
        for c, v in sorted(cc.items()):
            if c == 1:
                continue
            same = sum(1 for k, ans in v["answers"].items() if k in s and " ".join(words(ans)) == " ".join(words(s[k]["answer"])))
            L.append(f"\n{name}: {same}/{len(v['answers'])} answers at concurrency {c} are identical to its own concurrency-1 answers (greedy decoding is not batch-invariant).")
    L.append("")

    L.append("## Memory detail and how it was measured\n")
    L.append("GB10 has no separate VRAM: CPU and GPU share 128 GB of LPDDR5X and `nvidia-smi` reports device memory as `[N/A]`. "
             "Each number below comes from a named source:\n")
    L.append(f"| quantity (GiB unless noted) | {na} | {nb} | source |")
    L.append("|---|---|---|---|")
    for key, label, src in [
        ("weights_gib", "weights", "vLLM log `Model loading took X GiB` (torch allocation for the weights after load)"),
        ("kv_reserved_gib", "KV cache allocated", "vLLM log `reserved X GiB memory for KV Cache` (we pin it with `--kv-cache-memory-bytes 16G`)"),
        ("kv_tokens", "KV cache capacity (tokens)", "vLLM log `GPU KV cache size: N tokens`"),
        ("max_conc_8k", "max concurrent 8192-token requests", "vLLM log `Maximum concurrency for 8,192 tokens per request`"),
        ("graph_gib", "CUDA graph pool", "vLLM log `Graph capturing finished in .. took X GiB`"),
        ("initial_free_gib", "free memory seen by vLLM at engine start", "vLLM log `Initial free memory`"),
        ("cuda_delta_ready", "cudaMemGetInfo free drop, before -> ready", "`torch.cuda.mem_get_info()` from a probe process before launch and after /health OK"),
        ("cuda_delta_after", "cudaMemGetInfo free drop, before -> after benchmark", "same probe after the client finished"),
        ("idle_used", "node used memory before launch (MemTotal-MemAvailable)", "/proc/meminfo, 1 s sampler"),
        ("foot_ready", "footprint at ready", "sampler: used(ready) - used(idle)"),
        ("foot_peak_startup", "peak footprint during startup", "sampler max over launch..ready, minus idle"),
        ("foot_peak_bench", "peak footprint during benchmark", "sampler max over ready..client end, minus idle"),
        ("rss_ready", "vLLM processes RSS at ready", "psutil RSS summed over this user's vllm processes"),
        ("rss_peak", "vLLM processes RSS peak", "same"),
        ("page_cache_peak", "page cache peak (reclaimable, excluded from footprint)", "/proc/meminfo Cached"),
        ("smi_ready_gib", "GPU memory of the vLLM process at ready", "`nvidia-smi --query-compute-apps=pid,used_memory` (works per process on GB10, every 5 s)"),
        ("smi_peak_gib", "GPU memory of the vLLM process, peak", "same"),
        ("compile_s", "torch.compile time (s)", "vLLM log"),
        ("graph_s", "CUDA graph capture time (s)", "vLLM log"),
        ("init_engine_s", "engine init: profile + KV + warmup (s)", "vLLM log"),
    ]:
        L.append(f"| {label} | {fmt(ma[key])} | {fmt(mb[key])} | {src} |")
    L.append(f"\nnvidia-smi compute-apps raw samples: {na} {ma['smi_raw']}, {nb} {mb['smi_raw']}\n")

    # ---- side-by-side samples ----
    picks: list[dict] = []
    def add_pick(r, why):
        if r and r["id"] not in {p["id"] for p in picks}:
            r = dict(r)
            r["why"] = why
            picks.append(r)
    for r in only_a[:2]:
        add_pick(r, f"{na} passes the auto-check, {nb} fails")
    for r in only_b[:1]:
        add_pick(r, f"{nb} passes the auto-check, {na} fails")
    for r in neither[:1]:
        add_pick(r, "both fail the auto-check")
    by_sim = sorted(rows, key=lambda r: r["sim"]["word_ratio"])
    add_pick(next((r for r in by_sim if r["cat"] == "numeric"), None), "numeric item with the lowest similarity")
    add_pick(next((r for r in by_sim if r["cat"] == "long_context"), None), "long-context item with the lowest similarity")
    add_pick(by_sim[0], "lowest similarity overall")
    add_pick(by_sim[-1], "highest similarity overall")
    picks = picks[:6]

    def clip(s: str, n=1400):
        return s if len(s) <= n else s[:n] + f"\n... [{len(s) - n} more characters; full text in side_by_side.md]"

    def check_str(c):
        if c.get("pass") is None:
            return "n/a"
        bits = []
        for d in c["details"]:
            if d["type"] == "numeric":
                bits.append("numeric " + ("ok" if d["pass"] else f"miss (closest {d.get('closest')})"))
            else:
                bits.append(f"keywords {d['groups_hit']}/{d['groups_total']}")
        return ("PASS" if c["pass"] else "FAIL") + " (" + ", ".join(bits) + ")"

    L.append("## Side-by-side samples\n")
    L.append("Chosen automatically: disagreements on the auto-check first, then the least similar numeric and long-context answers, then the most and least similar overall. Answers are verbatim (clipped at 1400 characters here).\n")
    for p in picks:
        L.append(f"### {p['id']} ({p['cat']}) - {p['why']}\n")
        q = p["user"]
        if p["cat"] == "long_context":
            q = "[~2k-token lab handout omitted]\n" + q.split("Question:")[-1].strip()
        L.append("**Student:** " + q.replace("\n", "\n> ").strip() + "\n")
        L.append(f"Similarity {p['sim']['word_ratio']:.2f}, identical first {p['sim']['common_prefix_words']} words, exact={p['sim']['exact']}.\n")
        for name, rec, c in ((na, p["a"], p["ca"]), (nb, p["b"], p["cb"])):
            L.append(f"**{name}**: {check_str(c)}, {rec.get('completion_tokens')} tokens, finish={rec.get('finish_reason')}\n")
            L.append("```text\n" + clip(rec.get("answer", "")) + "\n```\n")

    L.append("## Per-item results\n")
    L.append(f"| id | {na} check | {nb} check | {na} out tok | {nb} out tok | {na} e2e s | {nb} e2e s | similarity | exact |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        L.append(f"| {r['id']} | {'pass' if r['ca'].get('pass') else 'FAIL'} | {'pass' if r['cb'].get('pass') else 'FAIL'} | "
                 f"{r['a'].get('completion_tokens')} | {r['b'].get('completion_tokens')} | {fmt(r['a'].get('e2e_s'),1)} | "
                 f"{fmt(r['b'].get('e2e_s'),1)} | {r['sim']['word_ratio']:.2f} | {'yes' if r['sim']['exact'] else ''} |")
    L.append("")

    L.append("## Exact serve commands\n")
    L.append("Run from `~/AI_ECE_Tutor/Model_Benchmarks` with `HF_HUB_OFFLINE=1`, a fresh `VLLM_CACHE_ROOT` (cold compile), on one GB10 via `serve_bench.sbatch`:\n")
    for name, R in ((na, A), (nb, B)):
        L.append(f"{name}:\n```bash\n{R['serve_cmd']}\n```")
        if R.get("extra_serve_args"):
            L.append(f"(EXTRA_SERVE_ARGS was set: `{R['extra_serve_args']}`)")
    L.append("\nRequest body (both): `temperature=0, top_p=1, seed=0, max_tokens=512, stream=true, "
             "stream_options.include_usage=true, chat_template_kwargs={\"enable_thinking\": false}`.\n")
    L.append("## Method notes\n")
    L.append("- Thinking off: no `<|think|>` token in the system turn; the server default is `--default-chat-template-kwargs '{\"enable_thinking\": false}'` and every request also sends `chat_template_kwargs.enable_thinking=false`, so the template appends an empty `<|channel>thought\\n<channel|>` block and the model answers directly (rendered prompt in `results/prompt_render.json`).\n"
             "- Text-only: `--language-model-only` sets every multimodal limit to 0, which in vLLM 0.30 also skips building and loading the vision tower.\n"
             "- Prefix caching is off (`--no-enable-prefix-caching`) so the shared system prompt and the repeated concurrency passes do not hit cache and TTFT reflects real prefill. Production should leave it on (vLLM's default).\n"
             "- Timing is client-side over a streaming `/v1/chat/completions` connection on the same node (127.0.0.1). TTFT = request sent to first non-empty content chunk; decode tok/s = (completion_tokens-1)/(e2e-TTFT); token counts come from the server's usage block. Two warm-up requests run before measurement.\n"
             "- Cold startup = `vllm serve` launch to first HTTP 200 from `/health`, including container start, weight load from the NFS-backed HF cache, torch.compile (empty cache) and CUDA-graph capture. The HF files may already be in the node's page cache from an earlier job, so weight-load time is a best case.\n"
             "- Similarity is difflib's SequenceMatcher ratio over whitespace-split words; it is a coarse measure of how far the greedy outputs drift, not a quality score.\n"
             "- GB10 workarounds used identically for both variants (details in `deployment_note.md`): `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `--safetensors-load-strategy eager`, `--gpu-memory-utilization 0.80`. "
             "Because eager holds a whole shard in RAM, the bf16 baseline was served from a byte-identical copy resharded into 15 shards of at most 4 GiB (`reshard.py` -> `/home/gopal21/.cache/task4_reshard/gemma-4-31B-it`, same tensor names, config, tokenizer and template). "
             "The W4A16 checkpoint was served as shipped (one 21.7 GiB file), so its *startup* peak includes a ~22 GiB eager read buffer that the resharded baseline avoids; steady-state memory is unaffected.\n"
             "- Pipeline smoke test: gemma-4-E2B-it, 6 prompts, concurrency 1 and 4 (`results/smoke.json`, Slurm job 681).\n"
             "- Auto-checks (`checks.py`): numeric items pass if any number in the answer, after SI-prefix/unit normalisation, is within tolerance of the correct value; keyword items need one match per required group. They are a cheap proxy and can mis-score a good answer that phrases things differently. Read the samples.\n")
    (RES / "summary.md").write_text("\n".join(L))

    # ---- full side-by-side file ----
    S = [f"# All answers, side by side ({na} vs {nb})\n", "Verbatim sequential (concurrency 1) answers.\n"]
    for r in rows:
        S.append(f"## {r['id']} ({r['cat']})\n")
        q = r["user"] if r["cat"] != "long_context" else "[lab handout omitted]\n" + r["user"].split("Question:")[-1].strip()
        S.append("**Student:** " + q.replace("\n", "\n> ") + "\n")
        S.append(f"similarity {r['sim']['word_ratio']:.2f}, exact={r['sim']['exact']}\n")
        for name, rec, c in ((na, r["a"], r["ca"]), (nb, r["b"], r["cb"])):
            S.append(f"**{name}** - {check_str(c)}, {rec.get('completion_tokens')} tokens, TTFT {fmt(rec.get('ttft_s'),3)} s, e2e {fmt(rec.get('e2e_s'),1)} s\n")
            S.append("```text\n" + rec.get("answer", "") + "\n```\n")
    (RES / "side_by_side.md").write_text("\n".join(S))
    print(f"wrote {RES/'summary.md'} and {RES/'side_by_side.md'}; accuracy {na} {a_ok}/{n}, {nb} {b_ok}/{n}; exact {exact}/{n}")


if __name__ == "__main__":
    main()
