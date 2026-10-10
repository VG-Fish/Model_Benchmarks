"""Build the comparison tables for summary.md from results/<config>.json (pure Python).

    python3 quant_qlora/serving/summarize.py > quant_qlora/serving/results/tables.md
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
QLORA = HERE.parent / "qlora"
ORDER = ["e2b", "e2b_fmt-auto", "e2b_merged", "e2b_merged_fmt-auto", "w4a16", "bf16", "bf16_merged"]
LABEL = {"e2b": "E2B bf16", "e2b_fmt-auto": "E2B bf16, default content format (+1 space token)",
         "e2b_merged": "E2B merged ckpt (no LoRA)",
         "e2b_merged_fmt-auto": "E2B merged ckpt, default content format (+1 space token)",
         "w4a16": "31B W4A16 QAT", "bf16": "31B bf16", "bf16_merged": "31B merged ckpt"}
MODE_LABEL = {"co_ta": "base (no adapter)", "tutor": "+ raw PEFT adapter",
              "tutor_kv": "+ k_eq_v-patched adapter"}


def pct(x):
    return "–" if x is None else f"{100 * x:.0f}%"


def num(x, f="{:.1f}"):
    return "–" if x is None else f.format(x)


def hf_rows(tag):
    m = json.loads((QLORA / "results" / tag / "metrics.json").read_text())["eval"]
    rows = []
    for mode in ("base", "adapter"):
        s = m["scores"][mode]
        p = m["generation"]["latency_probe_bs1"][mode]
        t = m["generation"]["timing"][mode]
        rows.append([f"HF+PEFT, NF4 base ({tag})", "base (adapter disabled)" if mode == "base" else "+ adapter",
                     "yes", pct(s["format_strict_rate"]), pct(s["fact_recall"]), pct(s["fact_full_recall_rate"]),
                     pct(s["no_leak_rate"]), num(s["mean_words"], "{:.0f}"), "reference",
                     num(p["mean_latency_s"]) + " (3 q)", num(p["mean_tokens_per_s"]) + " (natural)",
                     num(t["throughput_tokens_per_s"])])
    return rows


def main():
    head = ["Configuration", "Requests", "Loads?", "Format strict", "Lab-fact recall", "Full recall",
            "No-leak", "Mean words", "Same as HF text (exact / char-sim)", "Latency bs=1 s",
            "Decode tok/s bs=1", "Agg tok/s, 32 in flight"]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    done_ref = set()
    for cfg in ORDER:
        p = HERE / "results" / f"{cfg}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        ref = r["args"]["ref_tag"]
        if ref not in done_ref:
            for row in hf_rows(ref):
                print("| " + " | ".join(row) + " |")
            done_ref.add(ref)
        for name, md in r["modes"].items():
            b = md.get("batch", {})
            s = b.get("scores") or {}
            v = md.get("vs_hf", {})
            sq = md.get("seq", {})
            fx = md.get("fixed", {})
            lat = f"{num(sq.get('mean_e2e_s'))} ({sq.get('n', 0)} q)" if sq else "–"
            dec = f"{num(fx.get('bs1_mean_decode_tok_s'))} (fixed {fx.get('tokens_bs1')})" if fx.get("bs1") else "–"
            if sq.get("mean_decode_tok_s"):
                dec += f"; {num(sq['mean_decode_tok_s'])} natural"
            mode = "merged model" if md.get("kind") == "merged" else MODE_LABEL.get(name, name)
            print("| " + " | ".join([
                f"vLLM, {LABEL.get(cfg, cfg)}", f"`{name}` {mode}", "yes" if b.get("n_ok") else "NO",
                pct(s.get("format_strict_rate")), pct(s.get("fact_recall")), pct(s.get("fact_full_recall_rate")),
                pct(s.get("no_leak_rate")), num(s.get("mean_words"), "{:.0f}"),
                f"{v.get('exact_match')}/{v.get('n')} / {num(v.get('mean_char_similarity'), '{:.2f}')} vs HF {v.get('hf_mode')}",
                lat, dec, f"{num(b.get('agg_tok_s'))} (fixed: {num((fx.get('batch32') or {}).get('agg_tok_s'))})",
            ]) + " |")
    print()
    print("| Configuration | Startup s (to /health, incl. static adapter load) | Runtime /v1/load_lora_adapter s | "
          "1st / 2nd tiny request s (per model) | Prompt render = HF | MemAvailable before → ready GB |")
    print("|---|---|---|---|---|---|")
    for cfg in ORDER:
        p = HERE / "results" / f"{cfg}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        sm = r.get("server_meta") or {}
        rl = r.get("runtime_load") or {}
        firsts = "; ".join(f"`{n}` {md.get('first_two_tiny_requests_s')}" for n, md in r["modes"].items())
        pc = r.get("prompt_check", {})
        print(f"| {LABEL.get(cfg, cfg)} | {sm.get('startup_s')} | "
              f"{rl.get('load_s', '–')} (then 1st/2nd req {rl.get('first_two_requests_s', '–')}) | {firsts} | "
              f"{pc.get('n_identical')}/{pc.get('n')} | {sm.get('memavailable_gb_before')} → {sm.get('memavailable_gb_ready')} |")


if __name__ == "__main__":
    main()
