"""Summarize phase-0 runs: one block per launch (startup, kernel lines, MTP acceptance, exact match vs k0,
budget compliance, perf).  python3 phase0/summarize.py phase0/runs/<suite>-<job> [...] [--ref-k0 <dir>/k0]
Plain python3 (no deps), so it runs on the login node or locally after a pull.
"""
import argparse
import csv
import glob
import json
import os
import re
import statistics


def pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    i = (len(xs) - 1) * q
    lo = int(i)
    return xs[lo] + (xs[min(lo + 1, len(xs) - 1)] - xs[lo]) * (i - lo)


def load(path):
    return [json.loads(line) for line in open(path)] if os.path.exists(path) else []


def exact(base, cand):
    b = {r["question_id"]: r for r in base}
    n = same = ans = 0
    diffs = []
    for r in cand:
        if r["question_id"] not in b or r.get("error") or b[r["question_id"]].get("error"):
            continue
        n += 1
        x = b[r["question_id"]]
        # strip: with MTP the reasoning parser often drops the "\n\n" after </think> from the answer
        fa = (x.get("reasoning_text") or "").strip() + "\x00" + (x.get("answer_text") or "").strip()
        fb = (r.get("reasoning_text") or "").strip() + "\x00" + (r.get("answer_text") or "").strip()
        same += fa == fb
        ans += (x.get("answer_text") or "").strip() == (r.get("answer_text") or "").strip()
        if fa != fb:
            i = next((i for i, (p, q) in enumerate(zip(fa, fb)) if p != q), min(len(fa), len(fb)))
            diffs.append(f"{r['question_id']}@{i}/{len(fa)}")
    return n, same, ans, diffs


def kernel_lines(d):
    p = os.path.join(d, "vllm_server.log")
    if not os.path.exists(p):
        return []
    keep = []
    pat = re.compile(r"(for NVFP4 GEMM|linear backend override|Using \w+ for|Kernel for|kernel for|"
                     r"Resolved architecture|draft model|speculative|MTP|num_spec|Loading drafter|Model loading took|"
                     r"Error|ERROR|Traceback|WARNING.*(mtp|MTP|spec|budget|reason))")
    for line in open(p, errors="replace"):
        if pat.search(line):
            line = re.sub(r"^\((EngineCore|APIServer)[^)]*\)\s*", "", line.strip())
            line = re.sub(r"^(INFO|WARNING|ERROR) \d\d-\d\d [\d:]+ ", r"\1 ", line)
            if line not in keep:
                keep.append(line[:260])
    return keep[:40]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--ref-k0", default="")
    ap.add_argument("--kernel", action="store_true", help="print filtered server-log lines")
    a = ap.parse_args()
    for run in a.runs:
        print(f"#### {run}")
        for d in sorted(glob.glob(os.path.join(run, "*/"))):
            name = os.path.basename(d.rstrip("/"))
            st = open(os.path.join(d, "startup.txt")).read().strip() if os.path.exists(os.path.join(d, "startup.txt")) else "NO STARTUP"
            print(f"== {name}: {st}")
            if a.kernel:
                for line in kernel_lines(d):
                    print("   log:", line)
            for f in sorted(glob.glob(os.path.join(d, "answers_*.jsonl"))):
                rows = load(f)
                m = json.load(open(f.replace(".jsonl", ".metrics.json"))) if os.path.exists(f.replace(".jsonl", ".metrics.json")) else {}
                ok = [r for r in rows if not r.get("error")]
                tot = [r["total_s"] for r in ok]
                toks = sum(r.get("completion_tokens") or 0 for r in ok)
                print(f"   {os.path.basename(f)}: n={len(rows)} err={len(rows) - len(ok)} tokens={toks} "
                      f"sum_s={sum(tot):.0f} tok/s={toks / sum(tot) if tot else 0:.2f} p90_total={pct(tot, .9) or 0:.1f} "
                      f"think_mean={statistics.mean([r.get('reasoning_tokens_tok') or 0 for r in ok]) if ok else 0:.0f} "
                      f"finish={sorted(set(r.get('finish_reason') for r in ok))}")
                if m:
                    pp = {k: round(v, 3) for k, v in (m.get("per_pos_accept_rate") or {}).items() if v is not None}
                    print(f"      spec: drafts={m.get('drafts')} drafted={m.get('draft_tokens')} accepted={m.get('accepted_tokens')} "
                          f"mean_accept_len={m.get('mean_accept_len') and round(m['mean_accept_len'], 3)} "
                          f"accept_rate={m.get('draft_accept_rate') and round(m['draft_accept_rate'], 3)} per_pos={pp}")
                k0 = a.ref_k0 or os.path.join(run, "k0")
                k0f = os.path.join(k0, os.path.basename(f))
                if os.path.exists(k0f) and os.path.abspath(k0f) != os.path.abspath(f):
                    n, same, ans, diffs = exact(load(k0f), rows)
                    print(f"      exact vs {k0f.split('/runs/')[-1]}: full {same}/{n}, answer-only {ans}/{n}; diffs {diffs}")
            for f in sorted(glob.glob(os.path.join(d, "budget_*.jsonl"))):
                for r in load(f):
                    raw = r.get("raw") or {}
                    b = r.get("budget")
                    t = r.get("reasoning_tokens_tok")
                    ans = (r.get("answer_text") or "").strip().replace("\n", " ")
                    print(f"   budget {r['question_id'][:24]:24s} b={b:5d} think_tok={t} usage_rt={r.get('usage_reasoning_tokens')} "
                          f"over={(t - b) if (t is not None and b >= 0) else None} ans_tok={(r.get('completion_tokens') or 0) - (t or 0)} "
                          f"finish={r.get('finish_reason')} err={r.get('error', '')[:60]!r} ans0={ans[:60]!r}")
                    if raw:
                        print(f"      raw: end_think={raw.get('has_end_think')} n_end={raw.get('end_think_count')} "
                              f"think_tok_raw={raw.get('think_tokens_raw')} err={raw.get('error', '')[:80]!r} "
                              f"around={json.dumps((raw.get('around') or '')[-200:])[:260]}")
            for f in sorted(glob.glob(os.path.join(d, "perf_*.csv"))):
                rows = list(csv.DictReader(open(f)))
                for conc in sorted({r["target_conc"] for r in rows}, key=int):
                    rr = [r for r in rows if r["target_conc"] == conc and not r["error"]]
                    dec = [float(r["decode_tok_s"]) for r in rr if r["decode_tok_s"]]
                    tot = [float(r["total_s"]) for r in rr]
                    ttft = [float(r["ttft_s"]) for r in rr]
                    print(f"   perf {os.path.basename(f)} conc={conc} n={len(rr)} decode_tok_s mean={statistics.mean(dec) if dec else 0:.2f} "
                          f"p50={pct(dec, .5) or 0:.2f} | total_s p50={pct(tot, .5) or 0:.1f} p90={pct(tot, .9) or 0:.1f} "
                          f"| ttft p50={pct(ttft, .5) or 0:.2f} | agg tok/s={sum(int(r['out_tokens']) for r in rr) / max(1e-9, max(tot) if tot else 1) if conc == '1' else 0:.1f}")


if __name__ == "__main__":
    main()
