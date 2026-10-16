"""Deterministic answer voting without reference answers or grading targets.

Compare the last boxed/final answer, or the last nonempty answer line. Only a
standalone scalar (optionally ``Vout = ...``) receives numeric/unit normalization;
prose keeps its words, so opposite statements mentioning one number do not agree.
"""
from __future__ import annotations

from collections import Counter
import math
import re

from sweep.grade import extract_quantities, final_segment, normalise, strip_reasoning


def select_answer(samples: list[dict]) -> dict:
    """Return vote metadata; choose the first member of the largest agreement group."""
    keys: list[str | None] = []
    for sample in samples:
        answer = strip_reasoning(sample.get("answer_text") or "")
        lines = [line.strip() for line in answer.splitlines() if line.strip()]
        segment = final_segment(answer) or (lines[-1] if lines else "")
        text = " ".join(normalise(segment).split()).strip(" `.:;!?")
        if not text:
            keys.append(None)
            continue
        scalar = re.sub(r"^[A-Za-z_][A-Za-z0-9_]*(?:\([^()]*\))?\s*[=≈]\s*", "", text)
        quantities = extract_quantities(scalar)
        if (len(quantities) == 1 and not quantities[0].is_range and quantities[0].start == 0
                and quantities[0].end == len(scalar) and math.isfinite(quantities[0].value)):
            quantity = quantities[0]
            # The rule grader accepts these voltage conventions interchangeably;
            # voting preserves them because peak, peak-to-peak and RMS differ.
            convention = re.search(r"\b(Vpp|V_pp|Vpk|Vp|Vrms|Vdc|Vac)\b", scalar, re.I)
            unit = convention.group(0).casefold() if convention else quantity.unit
            keys.append(f"quantity:{quantity.value:.12g}:{unit}")
        else:
            keys.append("text:" + text.casefold())
    grouped = Counter(key for key in keys if key is not None)
    counts = [grouped[key] if key is not None else 0 for key in keys]
    selected = max(range(len(samples)), key=lambda i: counts[i]) if samples else None
    return {"method": "normalized_final_answer", "selected_index": selected,
            "counts": counts, "keys": keys}
