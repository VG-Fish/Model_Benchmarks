#!/usr/bin/env python3
"""N-gram overlap check: held-out items vs. an existing eval file.

Flags any held-out user prompt that looks like a paraphrase of an existing
item. The system prompt and the standard answer-format suffixes are stripped
before comparison because every item shares them verbatim.

Metrics per held-out item (max over all reference items):
  containment = |ngrams(new) & ngrams(ref)| / |ngrams(new)|
  jaccard     = |ngrams(new) & ngrams(ref)| / |ngrams(new) | ngrams(ref)|

Fails (exit 1) if any containment > --max-containment (default 0.20) or any
jaccard > --max-jaccard (default 0.15). Also fails if an id collides.

Usage:
  python evals/check_overlap.py --new evals/ece2k7_hard_heldout_v1.jsonl \
      --ref evals/ece2k7.jsonl [--n 5] [--json]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

SUFFIX_PATTERNS = [
    r"give the corrected result and end with final answer:.*$",
    r"choose the single best option, briefly explain, and end with final answer:.*$",
    r"end with final answer:.*$",
]


def load_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def user_text(item: dict) -> str:
    """Concatenate user turns only (drops system prompt and assistant turns)."""
    parts = [m.get("content", "") for m in item.get("messages", []) if m.get("role") == "user"]
    return "\n".join(p if isinstance(p, str) else json.dumps(p) for p in parts)


def clean(text: str) -> str:
    t = text.lower()
    for pat in SUFFIX_PATTERNS:
        t = re.sub(pat, " ", t, flags=re.MULTILINE | re.DOTALL)
    return t


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", clean(text))


def ngrams(toks: list[str], n: int) -> set[tuple[str, ...]]:
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def compare(new_rows: list[dict], ref_rows: list[dict], n: int = 5) -> list[dict]:
    ref_grams = [(r["id"], ngrams(tokens(user_text(r)), n)) for r in ref_rows]
    out = []
    for item in new_rows:
        g = ngrams(tokens(user_text(item)), n)
        best = {"id": item["id"], "max_containment": 0.0, "max_jaccard": 0.0,
                "nearest_by_containment": None, "nearest_by_jaccard": None, "shared": 0}
        for rid, rg in ref_grams:
            if not g or not rg:
                continue
            inter = len(g & rg)
            c = inter / len(g)
            j = inter / len(g | rg)
            if c > best["max_containment"]:
                best.update(max_containment=c, nearest_by_containment=rid, shared=inter)
            if j > best["max_jaccard"]:
                best.update(max_jaccard=j, nearest_by_jaccard=rid)
        out.append(best)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new", default="evals/ece2k7_hard_heldout_v1.jsonl")
    ap.add_argument("--ref", default="evals/ece2k7.jsonl")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--max-containment", type=float, default=0.20)
    ap.add_argument("--max-jaccard", type=float, default=0.15)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    new_rows, ref_rows = load_jsonl(a.new), load_jsonl(a.ref)
    collisions = sorted({r["id"] for r in new_rows} & {r["id"] for r in ref_rows})
    res = compare(new_rows, ref_rows, a.n)
    flagged = [r for r in res if r["max_containment"] > a.max_containment or r["max_jaccard"] > a.max_jaccard]
    summary = {
        "n": a.n, "new_items": len(new_rows), "ref_items": len(ref_rows),
        "max_containment": max((r["max_containment"] for r in res), default=0.0),
        "max_jaccard": max((r["max_jaccard"] for r in res), default=0.0),
        "thresholds": {"containment": a.max_containment, "jaccard": a.max_jaccard},
        "flagged": flagged, "id_collisions": collisions,
        "pass": not flagged and not collisions,
    }
    if a.json:
        print(json.dumps({"summary": summary, "items": res}, indent=1))
    else:
        for r in sorted(res, key=lambda r: -r["max_containment"])[:5]:
            print(f"{r['id']:<48} contain={r['max_containment']:.3f} jacc={r['max_jaccard']:.3f} "
                  f"nearest={r['nearest_by_containment']}")
        print(f"word-{a.n}gram: {len(new_rows)} new vs {len(ref_rows)} ref; "
              f"max containment {summary['max_containment']:.3f} (limit {a.max_containment}), "
              f"max jaccard {summary['max_jaccard']:.3f} (limit {a.max_jaccard}); "
              f"id collisions {len(collisions)}; {'PASS' if summary['pass'] else 'FAIL'}")
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
