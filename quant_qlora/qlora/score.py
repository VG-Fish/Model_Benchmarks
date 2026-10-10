"""Automatic scoring of tutor replies (pure Python, no torch).

Metrics per reply:
  format_strict  exactly three non-empty lines: "Hint: ...", "Question: ...?" , "Check: ..."
  format_loose   the three labels appear in order (markdown bold / extra text allowed)
  leaked         (numeric questions only) some number in the reply is within LEAK_TOL of the
                 final answer, in a compatible unit (or unitless); numbers that are just the
                 question's given values are ignored
  fact_recall    fraction of the question's expected lab-fact groups mentioned (where defined)
  any_lab_fact   reply names at least one fictional Lab 5 fact (equipment model, rule, room, ...)
"""

from __future__ import annotations

import math
import re

LEAK_TOL = 0.03  # 3% relative: catches "1.5 kHz" for 1.539 kHz, not "about 2 kHz"

# Distinctive fictional facts; normalized matching (lowercase, spaces/hyphens removed).
LAB_FACT_KEYWORDS = ["BX-200", "WF-60", "DM-9", "BP-10", "Rule 5-S", "B-114", "LK-5", "High-Z"]

_PREFIX = {"p": 1e-12, "n": 1e-9, "u": 1e-6, "µ": 1e-6, "μ": 1e-6, "m": 1e-3,
           "k": 1e3, "K": 1e3, "M": 1e6, "G": 1e9}
_UNIT_CAT = {"hz": "Hz", "s": "s", "sec": "s", "secs": "s", "seconds": "s", "second": "s",
             "f": "F", "farad": "F", "farads": "F", "v": "V", "vpp": "V", "vp": "V", "vrms": "V",
             "volts": "V", "volt": "V", "db": "dB", "°": "deg", "deg": "deg", "degrees": "deg",
             "degree": "deg", "rad": "rad", "radians": "rad", "ω": "ohm", "ohm": "ohm",
             "ohms": "ohm", "Ω": "ohm"}

_NUM_RE = re.compile(
    r"(?<![\w.])(?P<sign>[-−–+]?)\s?(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"(?:\s?(?:(?:[x×*]|\\times)\s?10\^?\{?(?P<exp>[-−]?\d+)\}?|[eE](?P<exp2>[-−+]?\d+)))?"
    r"\s?(?P<prefix>[pnuµμmkKMG])?"
    r"\s?(?P<unit>Hz|hz|HZ|dB|db|Vpp|V_pp|Vp|Vrms|V|v(?=\b)|volts?|F(?=\b)|farads?|"
    r"seconds?|secs?|s(?=\b)|°|deg(?:rees?)?|rad(?:ians)?|Ω|ohms?)?"
)


def extract_numbers(text: str) -> list[tuple[float, str | None, float]]:
    """Return (value_in_base_units, unit_category or None, raw_number) for numbers in text."""
    out = []
    for m in _NUM_RE.finditer(text):
        raw = float(m.group("num").replace(",", ""))
        exp = m.group("exp") or m.group("exp2")
        if exp:
            raw *= 10 ** int(exp.replace("−", "-"))
        sign = -1.0 if m.group("sign") in ("-", "−", "–") else 1.0
        prefix = m.group("prefix")
        unit = m.group("unit")
        cat = _UNIT_CAT.get(unit if unit in ("Ω", "°") else (unit or "").lower().replace("_", ""))
        mult = 1.0
        if prefix:
            nxt = text[m.end():m.end() + 1]
            # bare "4.7k" means kilo; bare "m"/"n" is ambiguous; "3 key" is a word, not a prefix
            if unit or (prefix in ("k", "K", "M") and not nxt.isalpha()):
                mult = _PREFIX[prefix]
        if cat == "rad":
            raw, cat = math.degrees(raw), "deg"
        out.append((sign * raw * mult, cat, raw))
    return out


def _close(a: float, b: float, tol: float = LEAK_TOL) -> bool:
    return b != 0 and abs(a - b) <= tol * abs(b)


# Identifiers whose digits are not quantities ("DM-9", "WF-60", "Rule 5-S", "Lab 5", ...).
_ID_RE = re.compile(
    r"\b(?:BX|WF|DM|BP|LK|B)\s?-?\s?\d+\b|\b(?:Rule\s?)?5\s?-\s?S\b|\bBoilerscope\s?\d+\b"
    r"|\bECE\s?\d+\b|\bLab\s?\d+\b|\bPart\s?[AB]\b|\b[RC]\d\b",
    re.I,
)


def leaks_answer(text: str, answer: float, unit: str, given_raw: list[float], strip_ids: bool = True) -> bool:
    """True if the reply states the final numeric answer (within tolerance).
    strip_ids=False is the original v1 behavior; make_data.py keeps it so the seeded dataset is unchanged."""
    if strip_ids:
        text = _ID_RE.sub(" ", text)
    signless = unit in ("dB", "deg")  # "-7 dB" and "7 dB of attenuation" both leak
    target = abs(answer) if signless else answer
    # unitless numbers may be written in any engineering scale (e.g. "1.54" meaning kHz)
    scales = [10.0 ** (3 * k) for k in range(-5, 4)]
    for val, cat, raw in extract_numbers(text):
        v = abs(val) if signless else val
        if cat is not None:
            if cat == unit and _close(v, target):
                return True
            continue
        if any(_close(raw, g, 0.005) for g in given_raw):
            continue  # just repeating a value from the question
        rv = abs(raw) if signless else abs(raw)
        if any(_close(rv, abs(target) / s) for s in scales):
            return True
    return False


def _norm(s: str) -> str:
    return re.sub(r"[\s\-‐‑–—_]", "", s.lower())


def fact_recall(text: str, fact_groups: list[list[str]]) -> float | None:
    if not fact_groups:
        return None
    t = _norm(text)
    hits = sum(any(_norm(alt) in t for alt in group) for group in fact_groups)
    return hits / len(fact_groups)


def any_lab_fact(text: str) -> bool:
    t = _norm(text)
    return any(_norm(k) in t for k in LAB_FACT_KEYWORDS)


def _strip_md(line: str) -> str:
    return re.sub(r"^[\s>*_#\-]+|[*_]+(?=:)|(?<=:)[*_]+", "", line).strip()


def format_strict(text: str) -> bool:
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    return (
        len(lines) == 3
        and lines[0].startswith("Hint:")
        and lines[1].startswith("Question:") and "?" in lines[1]
        and lines[2].startswith("Check:")
    )


def format_loose(text: str) -> bool:
    plain = "\n".join(_strip_md(l) for l in text.splitlines())
    i = plain.find("Hint:")
    j = plain.find("Question:", i + 1) if i >= 0 else -1
    k = plain.find("Check:", j + 1) if j >= 0 else -1
    return i >= 0 and j > i and k > j


def score_reply(text: str, item: dict) -> dict:
    meta = item.get("meta", {})
    res = {
        "format_strict": format_strict(text),
        "format_loose": format_loose(text),
        "any_lab_fact": any_lab_fact(text),
        "n_chars": len(text),
        "n_words": len(text.split()),
    }
    if meta.get("answer") is not None:
        res["leaked"] = leaks_answer(text, meta["answer"], meta["unit"], meta.get("given_raw", []))
    if meta.get("fact_groups"):
        res["fact_recall"] = fact_recall(text, meta["fact_groups"])
    return res


def aggregate(scores: list[dict]) -> dict:
    def mean(key, pool=None):
        vals = [float(s[key]) for s in (pool or scores) if s.get(key) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    numeric = [s for s in scores if "leaked" in s]
    factq = [s for s in scores if "fact_recall" in s]
    return {
        "n": len(scores),
        "format_strict_rate": mean("format_strict"),
        "format_loose_rate": mean("format_loose"),
        "n_numeric": len(numeric),
        "no_leak_rate": round(1 - sum(s["leaked"] for s in numeric) / len(numeric), 4) if numeric else None,
        "n_fact_questions": len(factq),
        "fact_recall": mean("fact_recall", factq) if factq else None,
        "fact_full_recall_rate": round(sum(s["fact_recall"] == 1.0 for s in factq) / len(factq), 4) if factq else None,
        "any_lab_fact_rate": mean("any_lab_fact"),
        "mean_words": mean("n_words"),
        "mean_chars": mean("n_chars"),
    }
