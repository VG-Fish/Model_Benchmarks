"""Pipeline-test data for the Swift-1.5 QLoRA smoke: take N records of data/train.jsonl (chat
`messages`, answer-only) and give them synthetic thinking blocks of four lengths, one per
reasoning level, so the run exercises thinking-off turns, short thinking and near-max-length
sequences. The thinking text is filler stitched from other replies: this only tests the
pipeline (masking, memory, speed), it is NOT training data.

    python make_smoke_data.py --n 48 --out data/smoke_swift.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
# approximate thinking length in words per level (about 1.7 tokens per word with this filler)
LEVEL_WORDS = {"off": 0, "low": 40, "medium": 400, "high": 1900}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(HERE / "data/train.jsonl"))
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--out", default=str(HERE / "data/smoke_swift.jsonl"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    recs = [json.loads(l) for l in open(args.src) if l.strip()]
    pool = " ".join(m["content"] for r in recs for m in r["messages"] if m["role"] == "assistant").split()
    picked = rng.sample(recs, args.n)
    levels = list(LEVEL_WORDS)
    with open(args.out, "w") as f:
        for i, r in enumerate(picked):
            level = levels[i % len(levels)]
            msgs = [dict(m) for m in r["messages"]]
            words = LEVEL_WORDS[level]
            if words:
                start = rng.randrange(0, len(pool) - words)
                q = msgs[1]["content"]
                think = (f"The student asks: {q} Let me work out what they need before replying. "
                         + " ".join(pool[start:start + words])
                         + " So I should give a hint and a guiding question, not the final answer.")
                msgs[2]["reasoning_content"] = think
            f.write(json.dumps({"id": f"smoke-{i:03d}", "level": level, "messages": msgs}) + "\n")
    print(f"wrote {args.n} records to {args.out}")


if __name__ == "__main__":
    main()
