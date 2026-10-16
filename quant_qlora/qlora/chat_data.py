"""Turn chat-format training records into (input_ids, labels) with the model's OWN chat template.

Record format (one JSON object per line, see README.md):
    {"id": "...", "messages": [{"role": "system", ...}, {"role": "user", ...},
                               {"role": "assistant", "content": "answer",
                                "reasoning_content": "thinking (optional)"}],
     "chat_template_kwargs": {...}   # optional, passed to apply_chat_template
    }

The token sequence is the full conversation exactly as `tokenizer.apply_chat_template` renders
it. Loss goes on the assistant turns only, and for each assistant turn the supervised span is
"everything the model generates at inference": the text after the generation prompt that the
server would render for the preceding messages, up to and including the end-of-turn token
(<|im_end|> for Qwen). For Swift-1.5 / Qwen3.5 that is

    prompt  ... <|im_start|>assistant\\n<think>\\n          (thinking on)
    target  {reasoning}\\n</think>\\n\\n{answer}<|im_end|>

and for an assistant turn with no reasoning (thinking off, enable_thinking=False)

    prompt  ... <|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n
    target  {answer}<|im_end|>

so the thinking block is trained exactly as the template renders it, and the empty think block
of a thinking-off turn stays in the prompt, as vLLM sends it. enable_thinking per turn is
`chat_template_kwargs["enable_thinking"]` when the record sets it, else whether that assistant
turn has non-empty reasoning. Prompt and target pieces are tokenized separately (the server
tokenizes the prompt on its own, and the model emits the target token by token), and the pieces
are checked to decode back to the rendered text.

Pure tokenizer code (no torch): `python chat_data.py --model ... --data ...` prints a dry run.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

END_OF_TURN_CANDIDATES = ("<|im_end|>", "<turn|>", "<end_of_turn>", "<|eot_id|>")


def render(tok, messages, add_generation_prompt: bool, **kw) -> str:
    out = tok.apply_chat_template(messages, tokenize=False,
                                  add_generation_prompt=add_generation_prompt, **kw)
    assert isinstance(out, str), type(out)
    return out


def end_of_turn_text(tok) -> str:
    vocab = tok.get_vocab()
    for t in END_OF_TURN_CANDIDATES:
        if t in vocab:
            return t
    raise ValueError("no known end-of-turn token in the tokenizer vocab")


def _reasoning(m: dict) -> str:
    r = m.get("reasoning_content")
    if r is None:
        r = m.get("reasoning")  # vLLM's newer field name
    return r if isinstance(r, str) else ""


def _normalize(messages: list[dict]) -> list[dict]:
    """Keep the template's view of each message; map `reasoning` -> `reasoning_content`."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("role") == "assistant" and "reasoning_content" not in m and isinstance(m.get("reasoning"), str):
            m["reasoning_content"] = m.pop("reasoning")
        out.append(m)
    return out


def segments(tok, rec: dict, train_on: str = "all") -> list[tuple[str, bool]]:
    """Split the rendered conversation into (text, supervised) pieces."""
    msgs = _normalize(rec["messages"])
    kw = dict(rec.get("chat_template_kwargs") or {})
    eot = end_of_turn_text(tok)
    full = render(tok, msgs, False, **kw)
    turns = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
    if not turns:
        raise ValueError(f"{rec.get('id')}: no assistant turn")
    if train_on == "last":
        turns = turns[-1:]
    segs, pos = [], 0
    for i in turns:
        think = kw.get("enable_thinking", bool(_reasoning(msgs[i]).strip()))
        prompt = render(tok, msgs[:i], True, **{**kw, "enable_thinking": think})
        upto = render(tok, msgs[:i + 1], False, **kw)
        if not upto.startswith(prompt):
            raise ValueError(f"{rec.get('id')} turn {i}: generation prompt is not a prefix of the rendered turn "
                             f"(enable_thinking={think}); prompt tail {prompt[-60:]!r} vs {upto[len(prompt)-60:len(prompt)+20]!r}")
        if not full.startswith(upto):
            # The template rewrites earlier turns once later ones exist (e.g. strips old reasoning):
            # only the last assistant turn is rendered as the model would generate it.
            if i != turns[-1]:
                continue
            raise ValueError(f"{rec.get('id')}: rendered conversation does not extend turn {i}")
        end = upto.rfind(eot)
        if end < len(prompt):
            raise ValueError(f"{rec.get('id')} turn {i}: no {eot} after the generation prompt")
        end += len(eot)
        if len(prompt) < pos:
            raise ValueError(f"{rec.get('id')} turn {i}: overlapping turns")
        segs.append((full[pos:len(prompt)], False))
        segs.append((full[len(prompt):end], True))
        pos = end
    segs.append((full[pos:], False))
    assert "".join(s for s, _ in segs) == full
    return [(s, sup) for s, sup in segs if s]


def build_example(tok, rec: dict, max_len: int, train_on: str = "all") -> dict:
    ids, labels = [], []
    for text, sup in segments(tok, rec, train_on):
        piece = tok(text, add_special_tokens=False)["input_ids"]
        ids += piece
        labels += piece if sup else [-100] * len(piece)
    n_sup = sum(l != -100 for l in labels)
    msgs = rec["messages"]
    has_think = any(m["role"] == "assistant" and _reasoning(m).strip() for m in msgs)
    return {"id": rec.get("id"), "input_ids": ids, "labels": labels, "n_tokens": len(ids),
            "n_supervised": n_sup, "n_prompt": len(ids) - n_sup, "too_long": len(ids) > max_len,
            "thinking": has_think, "level": rec.get("level")}


def load_examples(tok, records: list[dict], max_len: int, overlong: str = "drop",
                  train_on: str = "all") -> tuple[list[dict], dict]:
    """Build every example; drop (or truncate) the ones longer than max_len. Returns (examples, stats)."""
    exs = [build_example(tok, r, max_len, train_on) for r in records]
    n_long = sum(e["too_long"] for e in exs)
    if overlong == "drop":
        kept = [e for e in exs if not e["too_long"]]
    else:
        kept = []
        for e in exs:
            if e["too_long"]:
                e = {**e, "input_ids": e["input_ids"][:max_len], "labels": e["labels"][:max_len]}
                e["n_supervised"] = sum(l != -100 for l in e["labels"])
                e["n_tokens"] = max_len
            kept.append(e)
        kept = [e for e in kept if e["n_supervised"] > 0]
    lens = [e["n_tokens"] for e in kept] or [0]
    stats = {
        "n_records": len(records), "n_kept": len(kept), "n_overlong": n_long, "overlong_policy": overlong,
        "n_with_thinking": sum(e["thinking"] for e in kept),
        "levels": dict(Counter(str(e["level"]) for e in kept)),
        "tokens": sum(lens), "supervised_tokens": sum(e["n_supervised"] for e in kept),
        "seq_len_mean": round(sum(lens) / max(1, len(kept)), 1), "seq_len_max": max(lens),
        "seq_len_p90": sorted(lens)[int(0.9 * (len(lens) - 1))],
    }
    return kept, stats


def main():
    ap = argparse.ArgumentParser(description="dry run: render, tokenize and mask a data file")
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--show", type=int, default=2, help="print the masked layout of the first N examples")
    args = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    recs = [json.loads(l) for l in open(args.data) if l.strip()]
    exs, stats = load_examples(tok, recs, args.max_seq_len)
    print(json.dumps(stats, indent=1))
    for e in exs[:args.show]:
        ids, lab = e["input_ids"], e["labels"]
        assert tok.decode(ids) == "".join(s for s, _ in segments(tok, next(r for r in recs if r.get("id") == e["id"])))
        first = next(i for i, l in enumerate(lab) if l != -100)
        print(f"--- {e['id']} tokens={e['n_tokens']} supervised={e['n_supervised']}")
        print("PROMPT TAIL :", repr(tok.decode(ids[max(0, first - 12):first])))
        print("TARGET      :", repr(tok.decode([t for t in lab if t != -100])[:400]))


if __name__ == "__main__":
    main()
