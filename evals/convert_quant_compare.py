"""Build evals/placeholder.jsonl from quant_qlora/quant_compare/eval_set.jsonl.

Each item's checks.py "checks" become a grading block that gives the same verdicts:
  one numeric check   -> {"type": "numeric", ..., "pick": "any", "ranges": "endpoints"}
  keyword groups only -> {"type": "rubric", "mode": "all", "criteria": [{"any": group}, ...]}
  numeric + keywords  -> rubric (mode all) with a numeric criterion plus one per group
pick "any" and ranges "endpoints" reproduce checks.py (any number with the right unit within
tolerance passes). New items should use the defaults instead (pick "final", ranges "strict").

    python evals/convert_quant_compare.py [--src ...] [--out evals/placeholder.jsonl]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "quant_qlora/quant_compare/eval_set.jsonl"
OUT = ROOT / "evals/placeholder.jsonl"


def numeric_spec(c: dict) -> dict:
    return {"value": c["value"], "unit": c["unit"], "rel_tol": c["rel_tol"],
            "sign": "ignore" if c.get("allow_abs") else "strict",
            "pick": "any", "ranges": "endpoints"}


def convert_checks(checks: list[dict]) -> dict:
    if len(checks) == 1 and checks[0]["type"] == "numeric":
        return {"type": "numeric", **numeric_spec(checks[0])}
    crits = []
    for c in checks:
        if c["type"] == "numeric":
            crits.append({"id": "value", "numeric": numeric_spec(c)})
        elif c["type"] == "keywords":
            for j, g in enumerate(c["groups"]):
                crits.append({"id": f"kw{len([x for x in crits if 'any' in x]) + 1}", "any": g})
        else:
            raise ValueError(c["type"])
    return {"type": "rubric", "mode": "all", "criteria": crits}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = []
    for line in open(a.src):
        if not line.strip():
            continue
        it = json.loads(line)
        out.append({"id": it["id"], "category": it["category"], "messages": it["messages"],
                    "grading": convert_checks(it["checks"]),
                    "source": "quant_compare/eval_set.jsonl"})
    Path(a.out).write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out))
    print(f"wrote {len(out)} items to {a.out}")


if __name__ == "__main__":
    main()
