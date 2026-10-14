#!/usr/bin/env python3
"""Merge loadgen results into one comparison (markdown, a flat CSV of per-cell stats, a CSV per model).

Reads results/results_*.csv (the matrix), results/thinking_*.csv (thinking-on probe) and
results/meta_*.json (startup/memory from collect_meta.py). Standard library only, so it runs on
any laptop:  python3 report.py --dir results --out results/summary.md
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

WL_ORDER = {"ctx2k": 0, "ctx4k": 1, "ctx8k": 2}


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def minus(a, b):
    return a - b if a is not None and b is not None else None


def fmt(v, d=2):
    return "–" if v is None else f"{v:.{d}f}"


def load_rows(paths):
    rows = []
    for p in paths:
        with open(p, newline="") as f:
            rows += list(csv.DictReader(f))
    return rows


def latest_run_only(rows):
    """Keep, per engine and mode, only rows from that engine's most recent run_id."""
    last = {}
    for r in rows:
        last[(r["engine"], r["mode"])] = r["run_id"]   # files are appended in time order
    keep = {(e, m, rid) for (e, m), rid in last.items()}
    return [r for r in rows if (r["engine"], r["mode"], r["run_id"]) in keep]


def cell_stats(rs):
    ok = [r for r in rs if not r["error"]]
    out = {"n": len(rs), "ok": len(ok), "errors": len(rs) - len(ok),
           "error_kinds": sorted({r["error"] for r in rs if r["error"]})}
    if not ok:
        return out
    g = lambda k: [x for x in (fnum(r.get(k)) for r in ok) if x is not None]  # noqa: E731
    ttft, e2e, dec, ttfa = g("ttft_s"), g("total_s"), g("decode_tok_s"), g("ttfa_s")
    starts = g("t_send_epoch")
    ends = [fnum(r["t_send_epoch"]) + fnum(r["total_s"]) for r in ok if fnum(r.get("t_send_epoch"))]
    span = (max(ends) - min(starts)) if starts and ends else None
    out.update(
        prompt_tokens=pct(g("prompt_tokens"), 0.5), out_tokens_mean=sum(g("out_tokens")) / len(ok),
        ttft_p50=pct(ttft, .5), ttft_p90=pct(ttft, .9), ttft_p99=pct(ttft, .99),
        ttfa_p50=pct(ttfa, .5), ttfa_p90=pct(ttfa, .9),
        e2e_p50=pct(e2e, .5), e2e_p90=pct(e2e, .9), e2e_p99=pct(e2e, .99),
        dec_p50=pct(dec, .5), reasoning_mean=sum(g("reasoning_tokens")) / len(ok),
        hit_cap=sum(r.get("finish_reason") == "length" for r in ok),
        span_s=span,
        agg_tok_s=(sum(g("out_tokens")) / span) if span else None,
        req_s=(len(ok) / span) if span else None)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ttft-slo", type=float, default=3.0,
                    help="p90 TTFT (s) a student will tolerate; used for the sustainable-rate column")
    ap.add_argument("--knee", type=float, default=1.5,
                    help="open mode: flag the first rate whose p90 E2E exceeds knee x the lowest-rate p90")
    args = ap.parse_args()
    d = Path(args.dir)
    out_md = Path(args.out or d / "summary.md")
    rows = latest_run_only(load_rows(sorted(d.glob("results_*.csv"))))
    think = latest_run_only(load_rows(sorted(d.glob("thinking_*.csv"))))
    metas = {}
    for p in sorted(d.glob("meta_*.json")):
        m = json.loads(p.read_text())
        metas[m.get("key") or p.stem.removeprefix("meta_")] = m

    engines = sorted({r["engine"] for r in rows} | set(metas))
    cells = defaultdict(list)
    for r in rows:
        key = (r["engine"], r["mode"], r["workload"], r["target_conc"] or r["arrival_rate"])
        cells[key].append(r)
    stats = {k: cell_stats(v) for k, v in cells.items()}
    md = []
    flat = []
    models = []

    # ---------------------------------------------------------------- overview
    md += ["## Models and memory", "",
           "| model key | HF id | weights in memory (GiB) | checkpoint (GB) | cold startup (s) | KV cache (GiB) | KV tokens | max concurrent 12k-token requests | serving footprint (GiB) | peak footprint (GiB) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for e in engines:
        m = metas.get(e, {})
        lg = m.get("vllm_log", {}) or {}
        ms = m.get("mem_sampler", {}) or {}
        mr = dict(engine=e, hf_id=m.get("model"), ready=m.get("ready"),
                  weights_gib=(lg.get("model_loading") or {}).get("weights_gib"),
                  checkpoint_gb=(m.get("disk") or {}).get("weights_gb"), startup_s=m.get("startup_s"),
                  kv_gib=(lg.get("kv_reserved") or {}).get("kv_reserved_gib"),
                  kv_tokens=(lg.get("kv_tokens") or {}).get("tokens"),
                  max_conc_12k=(lg.get("max_concurrency") or {}).get("x"),
                  serving_gib=minus(ms.get("sys_used_at_ready_gib"), ms.get("sys_used_idle_gib")),
                  peak_gib=minus(ms.get("sys_used_peak_gib"), ms.get("sys_used_idle_gib")))
        models.append(mr)
        md.append(f"| {e} | {mr['hf_id'] or '–'} | {fmt(mr['weights_gib'], 1)} | {fmt(mr['checkpoint_gb'], 1)} | "
                  f"{fmt(mr['startup_s'], 0)} | {fmt(mr['kv_gib'], 0)} | {fmt(mr['kv_tokens'], 0)} | "
                  f"{fmt(mr['max_conc_12k'], 1)} | {fmt(mr['serving_gib'], 1)} | {fmt(mr['peak_gib'], 1)} |")
    md += ["", "Footprint = node used memory (MemTotal - MemAvailable, so page cache excluded) minus the idle "
           "level before launch; GB10's CPU and GPU share one 124 GiB pool. Serving = when /health first "
           "answered; peak = whole run including weight loading."]

    # ---------------------------------------------------------------- headline
    def s(e, mode, wl, c):
        return stats.get((e, mode, wl, str(c)), {})
    md += ["", "## Headline (thinking off, fixed 128-token answers)", "",
           "| model key | 1 student, 2k ctx: TTFT p50 (s) | 1 student: decode tok/s | 1 student, 2k: answer time p50 (s) | 8 students, 8k ctx: TTFT p90 (s) | 8 students, 8k: answer time p90 (s) | 8 students, 8k: total tok/s | errors |",
           "|---|---|---|---|---|---|---|---|"]
    for e in engines:
        a, b = s(e, "closed", "ctx2k", 1), s(e, "closed", "ctx8k", 8)
        errs = sum(v.get("errors", 0) for k, v in stats.items() if k[0] == e)
        md.append(f"| {e} | {fmt(a.get('ttft_p50'))} | {fmt(a.get('dec_p50'), 1)} | {fmt(a.get('e2e_p50'), 1)} | "
                  f"{fmt(b.get('ttft_p90'))} | {fmt(b.get('e2e_p90'), 1)} | {fmt(b.get('agg_tok_s'), 0)} | {errs} |")

    # ---------------------------------------------------------------- closed matrix
    md += ["", "## Closed loop: workload matrix (concurrency = students waiting at once)", "",
           "| model key | ctx | conc | ok/n | prompt tok | TTFT p50 | TTFT p90 | E2E p50 | E2E p90 | decode tok/s per req | total out tok/s | req/s |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in sorted((k for k in stats if k[1] == "closed"),
                    key=lambda k: (k[0], WL_ORDER.get(k[2], 9), int(k[3]))):
        v = stats[k]
        md.append(f"| {k[0]} | {k[2]} | {k[3]} | {v['ok']}/{v['n']} | {fmt(v.get('prompt_tokens'), 0)} | "
                  f"{fmt(v.get('ttft_p50'))} | {fmt(v.get('ttft_p90'))} | {fmt(v.get('e2e_p50'), 1)} | {fmt(v.get('e2e_p90'), 1)} | "
                  f"{fmt(v.get('dec_p50'), 1)} | {fmt(v.get('agg_tok_s'), 0)} | {fmt(v.get('req_s'), 3)} |")
        flat.append(dict(engine=k[0], mode="closed", workload=k[2], level=k[3], **{x: v.get(x) for x in v if x != "error_kinds"}))

    # ---------------------------------------------------------------- open loop + knee
    md += ["", "## Open loop: Poisson arrivals, where waiting starts to rise", "",
           f"Rates are multiples (x) of the req/s the model sustained at the highest closed concurrency for that context. "
           f"**knee** = first rate whose p90 E2E is more than {args.knee}x the lowest rate's; "
           f"**SLO ok** = p90 TTFT at most {args.ttft_slo:g} s.", "",
           "| model key | ctx | rate req/s (x) | ok/n | TTFT p50 | TTFT p90 | TTFT p99 | E2E p50 | E2E p90 | served req/s | flag |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    sustain = []
    for e in engines:
        for wl in sorted({k[2] for k in stats if k[0] == e and k[1] == "open"}, key=lambda w: WL_ORDER.get(w, 9)):
            ks = sorted((k for k in stats if k[0] == e and k[1] == "open" and k[2] == wl), key=lambda k: float(k[3]))
            base = stats[ks[0]].get("e2e_p90") if ks else None
            knee_hit, best_slo = None, None
            for k in ks:
                v = stats[k]
                frac = cells[k][0].get("rate_frac") or "–"
                flags = []
                if base and v.get("e2e_p90") and knee_hit is None and v["e2e_p90"] > args.knee * base:
                    knee_hit = float(k[3]); flags.append("**knee**")
                if v.get("ttft_p90") is not None and v["ttft_p90"] <= args.ttft_slo and not v["errors"]:
                    best_slo = float(k[3]); flags.append("SLO ok")
                md.append(f"| {e} | {wl} | {float(k[3]):.3f} ({frac}) | {v['ok']}/{v['n']} | {fmt(v.get('ttft_p50'))} | "
                          f"{fmt(v.get('ttft_p90'))} | {fmt(v.get('ttft_p99'))} | {fmt(v.get('e2e_p50'), 1)} | "
                          f"{fmt(v.get('e2e_p90'), 1)} | {fmt(v.get('req_s'), 3)} | {' '.join(flags)} |")
                flat.append(dict(engine=e, mode="open", workload=wl, level=k[3], rate_frac=frac,
                                 **{x: v.get(x) for x in v if x != "error_kinds"}))
            sustain.append((e, wl, best_slo, knee_hit))
    md += ["", "### Sustainable arrival rate per model", "",
           f"| model key | ctx | highest tested rate with p90 TTFT <= {args.ttft_slo:g} s (req/min) | knee rate (req/min) |",
           "|---|---|---|---|"]
    for e, wl, best, knee in sustain:
        md.append(f"| {e} | {wl} | {fmt(best * 60 if best else None, 1)} | {fmt(knee * 60 if knee else None, 1)} |")

    # ---------------------------------------------------------------- thinking probe
    if think:
        md += ["", "## Thinking on (2k ctx, natural answer length, 4096-token cap)", "",
               "Time to first answer token (TTFA) is what a student waits for when the reasoning is hidden.", "",
               "| model key | conc | ok/n | thinking tokens mean | total out tokens mean | hit cap | TTFA p50 (s) | TTFA p90 (s) | E2E p50 (s) | decode tok/s per req |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        tc = defaultdict(list)
        for r in think:
            tc[(r["engine"], r["target_conc"])].append(r)
        for (e, c), rs in sorted(tc.items()):
            v = cell_stats(rs)
            md.append(f"| {e} | {c} | {v['ok']}/{v['n']} | {fmt(v.get('reasoning_mean'), 0)} | {fmt(v.get('out_tokens_mean'), 0)} | "
                      f"{v.get('hit_cap', '–')} | {fmt(v.get('ttfa_p50'), 1)} | {fmt(v.get('ttfa_p90'), 1)} | "
                      f"{fmt(v.get('e2e_p50'), 1)} | {fmt(v.get('dec_p50'), 1)} |")
            flat.append(dict(engine=e, mode="thinking", workload="ctx2k", level=c,
                             **{x: v.get(x) for x in v if x != "error_kinds"}))

    # ---------------------------------------------------------------- errors
    errs = [(k, v["error_kinds"], v["errors"]) for k, v in stats.items() if v["errors"]]
    if errs:
        md += ["", "## Errors", "", "| model key | mode | ctx | level | errors | kinds |", "|---|---|---|---|---|---|"]
        for k, kinds, n in sorted(errs):
            md.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {n} | {', '.join(kinds)} |")

    out_md.write_text("\n".join(md) + "\n")
    if flat:
        fields = sorted({f for r in flat for f in r}, key=lambda f: (f not in ("engine", "mode", "workload", "level"), f))
        with open(out_md.with_name("cells.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader(); w.writerows(flat)
    if models:
        with open(out_md.with_name("models.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(models[0]))
            w.writeheader(); w.writerows(models)
    print("\n".join(md))
    print(f"\nwrote {out_md}, {out_md.with_name('cells.csv')} and {out_md.with_name('models.csv')}")


if __name__ == "__main__":
    main()
