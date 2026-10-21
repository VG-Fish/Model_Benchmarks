"""Rule-based grader for sweep runs, with an optional LLM judge.

Library:
    grade_answer(item, answer_text, judge=None) -> {"score", "method", "detail"}
    grade_records(records, items, judge=None)  -> one grade row per record
    load_eval(path) -> {id: item}  (validated; schema in evals/README.md)
    is_correct(grade) -> bool       (detail["pass"] is True)

CLI (after a run has finished, never during one):
    python -m sweep.grade <run_dir> [<run_dir> ...] [--eval <jsonl>]
                          [--judge <model> --judge-url <base_url>] [--force]
writes <run_dir>/grades.jsonl and <run_dir>/grades_meta.json.

Rules grade every item whose grading type is exact, numeric or rubric. Items of type judge
(or with no grading block) go to the judge when one is given, else they are "ungraded" with
score null. The judge is on or off for a whole results tree: grading refuses to mix the two
(or two different judges) unless --force.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from sweep.judge import JudgeError, SelfJudgeError, assert_not_under_test

RULES_VERSION = "1.2"
RULE_TYPES = ("exact", "numeric", "rubric")
GRADING_TYPES = RULE_TYPES + ("judge",)
REPO_ROOT = Path(__file__).resolve().parent.parent

# --------------------------------------------------------------------------------------
# text normalisation (superset of quant_compare/checks.py:normalise)
# --------------------------------------------------------------------------------------

_LATEX_SUBS = [
    (r"\\(?:text|mathrm|mathit|textrm|operatorname|mbox|textbf|mathbf)\s*\{([^{}]*)\}", r" \1 "),
    (r"\\Omega", "Ω"), (r"\\mu\s*", "µ"), (r"\\times", "×"), (r"\\cdot", "×"),
    (r"\\approx", "≈"), (r"\\sim", "≈"), (r"\\,|\\;|\\!|\\ |~", " "),
    (r"\\left|\\right", ""), (r"\\frac", " "), (r"\$", " "), (r"\\\(|\\\)|\\\[|\\\]", " "),
    (r"\*\*", " "),
    # additions over checks.py
    (r"\\pm", "±"), (r"\\%", "%"), (r"\^\s*\{?\\circ\}?|\\degree", "°"),
    (r"\\leq?(?![A-Za-z])", "<="), (r"\\geq?(?![A-Za-z])", ">="), (r"\\neq?(?![A-Za-z])", "!="),
    (r"\\(?:boxed|sqrt|tau|pi|quad|qquad|displaystyle|tfrac|dfrac)(?![A-Za-z])", " "),
]
_LATEX_RE = [(re.compile(p), r) for p, r in _LATEX_SUBS]
_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
_SPACES = str.maketrans({"\u00a0": " ", "\u2009": " ", "\u202f": " ", "\u2007": " ", "\u200b": ""})


def normalise(text: str) -> str:
    """LaTeX/Unicode/markdown clean-up used by every rule (numbers, keywords, exact)."""
    t = (text or "").translate(_SPACES).replace("\u2126", "Ω")  # ohm sign -> Greek omega
    for pat, rep in _LATEX_RE:
        t = pat.sub(rep, t)
    # Keep group boundaries: deleting them can join an exponent to a fraction's denominator.
    t = t.replace("{", " ").replace("}", " ")
    t = re.sub(r"(?<=\d)\s*–\s*(?=\d)", " to ", t)  # en dash between numbers is a range
    t = t.replace("−", "-").replace("–", "-").replace("⁻", "-")
    t = t.replace("Ω", " Ω").replace("kΩ", "k Ω")
    return t.translate(_SUP)


_THINK_RE = re.compile(r"<think>.*?</think>|<\|channel\>thought.*?<channel\|>", re.S)


def strip_reasoning(text: str) -> str:
    """Drop any reasoning block left in the answer (the harness should already have)."""
    t = _THINK_RE.sub("", text or "")
    if "</think>" in t:
        t = t.rsplit("</think>", 1)[1]
    return t.strip()


# --------------------------------------------------------------------------------------
# quantities
# --------------------------------------------------------------------------------------

_PREFIX = {"p": 1e-12, "n": 1e-9, "u": 1e-6, "µ": 1e-6, "μ": 1e-6, "m": 1e-3,
           "": 1.0, "k": 1e3, "K": 1e3, "M": 1e6, "G": 1e9}
_UNITS = {
    "s": "s", "sec": "s", "secs": "s", "second": "s", "seconds": "s",
    "hz": "Hz",
    "v": "V", "vpp": "V", "v_pp": "V", "vp": "V", "vpk": "V", "vrms": "V", "vdc": "V",
    "vac": "V", "volt": "V", "volts": "V",
    "a": "A", "amp": "A", "amps": "A", "ampere": "A", "amperes": "A",
    "ω": "ohm", "ohm": "ohm", "ohms": "ohm",
    "w": "W", "watt": "W", "watts": "W",
    "f": "F", "farad": "F", "farads": "F",
    "h": "H", "henry": "H", "henrys": "H", "henries": "H",
    "db": "dB", "%": "%", "°": "deg", "deg": "deg", "degree": "deg", "degrees": "deg",
    "rad": "rad", "radian": "rad", "radians": "rad", "rad/s": "rad/s",
    "bps": "bps", "baud": "bps",
}
_WORD_UNITS = {"kilohm": (1e3, "ohm"), "kilohms": (1e3, "ohm"),
               "megohm": (1e6, "ohm"), "megohms": (1e6, "ohm")}
UNITS = sorted(set(_UNITS.values()))

_NUM = r"(?<![\w.])(-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?|-?\.\d+)"
_EXP = r"(?:\s*(?:[eE]\s*([-+]?\d+)|(?:×|x|\*)\s*10\s*\^?\s*([-+]?\d+)))?"
_UNIT = (r"(?:\s*(?:(kilohms?|megohms?)|(p|n|u|µ|μ|m|k|K|M|G)?\s*"
         r"(Hz|hz|HZ|Ω|[Oo]hms?|Vpp|V_pp|Vp|Vpk|Vrms|V(?:dc|DC|ac|AC)|[Vv]olts?|V|[Aa]mperes?|"
         r"[Aa]mps?|A|W|[Ww]atts?|F|[Ff]arads?|H|[Hh]enr(?:y|ys|ies)|dB|db|sec(?:onds?|s)?|s|"
         r"rad/s|rad(?:ians?)?|bps|baud|%|°|deg(?:rees?)?))(?![A-Za-z]))?")
_TOKEN = re.compile(_NUM + _EXP + _UNIT)
_BARE_KILO = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s?([kKM])(?![A-Za-z])")  # "4.7k" -> ohm
_RKM = re.compile(r"(?<![\w.])(\d+)([kKMR])(\d+)(?!\w|\.\d)")                  # "4k7" -> 4.7k ohm


@dataclass
class Quantity:
    value: float          # base units; for a range, the low end
    unit: str             # canonical unit, "" when none was written
    start: int            # position in the normalised text
    end: int
    hi: float | None = None   # set for a range "lo to hi"
    mult: float = 1.0         # SI prefix multiplier as written (for range unit propagation)

    @property
    def is_range(self) -> bool:
        return self.hi is not None


def _parse_tokens(t: str) -> list[Quantity]:
    out: list[Quantity] = []
    for m in _TOKEN.finditer(t):
        raw, e1, e2, word_unit, prefix, unit = m.groups()
        literal, exp = raw.replace(",", ""), e1 or e2
        try:
            # Parse the complete number without constructing an unbounded integer power.
            v = float(literal + ("e" + exp if exp else ""))
        except ValueError:
            continue
        canon, mult = "", 1.0
        if word_unit:
            mult, canon = _WORD_UNITS[word_unit.lower()]
        elif unit:
            u = unit.lower()
            canon = _UNITS.get(u, _UNITS.get(u.rstrip("s"), ""))
            if prefix:
                mult = _PREFIX[prefix]
        value = v * mult
        if value == 0 and any(d in "123456789" for d in literal):
            value = math.nan  # Underflow is invalid, rather than a correct zero answer.
        out.append(Quantity(value, canon, m.start(), m.end(), mult=mult))
    seen = {(q.start, q.unit, q.value) for q in out}
    rkm_starts = set()
    for m in _RKM.finditer(t):
        mult = 1.0 if m.group(2) == "R" else _PREFIX[m.group(2)]
        v = float(f"{m.group(1)}.{m.group(3)}") * mult
        out.append(Quantity(v, "ohm", m.start(), m.end()))
        rkm_starts.add(m.start())
    for m in _BARE_KILO.finditer(t):
        if m.start() in rkm_starts:
            continue
        v = float(m.group(1)) * _PREFIX[m.group(2)]
        if (m.start(), "ohm", v) not in seen:
            out.append(Quantity(v, "ohm", m.start(), m.end()))
    out.sort(key=lambda q: (q.start, q.end))
    return out


_RANGE_GAP = re.compile(r"^(?:-|\s*to\s*|\s+and\s+)$")


def extract_quantities(text: str) -> list[Quantity]:
    """Every number in the text with its unit, base-unit value and position.

    Ranges ("4.5-5 V", "4.5–5 V", "4.5 to 5 V", "between 4.5 and 5 V") become one Quantity
    with value=lo, hi=hi; a unitless low end takes the high end's prefix and unit. A number
    after "±" is a tolerance: it is dropped and its unit given to the number before it.
    """
    t = normalise(text)
    toks = _parse_tokens(t)
    out: list[Quantity] = []
    i = 0
    while i < len(toks):
        q = toks[i]
        nxt = toks[i + 1] if i + 1 < len(toks) else None
        if nxt is not None and nxt.start >= q.end:
            gap = t[q.end:nxt.start]
            if gap.strip() == "±":
                if not q.unit and nxt.unit:
                    q = Quantity(q.value * nxt.mult, nxt.unit, q.start, q.end, mult=nxt.mult)
                out.append(q)
                i += 2
                continue
            is_range = bool(_RANGE_GAP.match(gap)) and (
                gap.strip() != "and" or re.search(r"between\s*$", t[:q.start], re.I))
            if is_range and nxt.unit and (q.unit in ("", nxt.unit)) and not nxt.is_range:
                lo = q.value if q.unit else q.value * nxt.mult
                if lo <= nxt.value or q.unit == "":
                    out.append(Quantity(lo, nxt.unit, q.start, nxt.end, hi=nxt.value,
                                        mult=nxt.mult))
                    i += 2
                    continue
        out.append(q)
        i += 1
    return out


# --------------------------------------------------------------------------------------
# final-answer segment
# --------------------------------------------------------------------------------------

_FINAL_MARK = re.compile(r"final answer|the answer is|\banswer\s*[:：]|\bresult\s*[:：]", re.I)


def _last_boxed(text: str) -> str | None:
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k]
    return None


def final_segment(text: str) -> str | None:
    """The part of the answer holding its final stated result: the last \\boxed{...}, else the
    paragraph after the last 'final answer' / 'the answer is' / 'Answer:' marker, else None."""
    boxed = _last_boxed(text)
    if boxed is not None:
        return boxed
    marks = list(_FINAL_MARK.finditer(text))
    if marks:  # up to the end of the paragraph the marker starts
        rest = text[marks[-1].end():].lstrip(" \t\r\n*_:：")
        return re.split(r"\n\s*\n", rest, maxsplit=1)[0]
    return None


# --------------------------------------------------------------------------------------
# rule: numeric
# --------------------------------------------------------------------------------------

def _unit_ok(q: Quantity, unit: str) -> bool:
    if unit in ("", None):
        return True
    if unit == "none":
        return q.unit == ""
    return q.unit == unit


def grade_numeric(text: str, g: dict) -> dict:
    ref = float(g["value"])
    unit = g.get("unit") or ""
    rel = float(g.get("rel_tol", 0.0))
    abst = float(g.get("abs_tol", 0.0))
    if ref == 0 and not abst:
        abst = rel  # checks.py: a zero reference uses rel_tol as an absolute tolerance
    ignore_sign = g.get("sign", "strict") == "ignore"
    pick = g.get("pick", "final")
    ranges = g.get("ranges", "strict")
    target = abs(ref) if ignore_sign else ref

    def close(v: float) -> bool:
        return math.isclose(abs(v) if ignore_sign else v, target, rel_tol=rel, abs_tol=abst)

    def err(v: float) -> float:
        v = abs(v) if ignore_sign else v
        return abs(v - target) / abs(target) if target else abs(v)

    def passes(q: Quantity) -> bool:
        if not q.is_range:
            return close(q.value)
        if ranges == "strict":
            return close(q.value) and close(q.hi)
        if ranges == "contains":
            lo, hi = sorted((q.value, q.hi))
            return close(lo) or close(hi) or lo <= (abs(ref) if ignore_sign else ref) <= hi
        return close(q.value) or close(q.hi)  # endpoints

    def q_err(q: Quantity) -> float:
        return err(q.value) if not q.is_range else max(err(q.value), err(q.hi))

    allq = extract_quantities(text)
    if any(not math.isfinite(q.value) or (q.hi is not None and not math.isfinite(q.hi)) for q in allq):
        return {"score": 0.0, "method": "numeric", "detail": {
            "pass": False, "reason": "numeric value outside finite floating-point range"}}
    cands = [q for q in allq if _unit_ok(q, unit)]
    detail: dict = {"n_candidates": len(cands)}
    wrong_unit = any(not _unit_ok(q, unit) and close(q.value) for q in allq if not q.is_range)

    chosen: Quantity | None = None
    if pick == "any":
        ok = [q for q in cands if passes(q)]
        if ok:
            chosen = ok[0]
        elif cands:
            best = min(cands, key=q_err)
            detail["closest"] = best.value
            detail["rel_err"] = round(q_err(best), 5)
    else:
        if pick == "final":
            seg = final_segment(text)
            seg_c = [q for q in extract_quantities(seg) if _unit_ok(q, unit)] if seg else []
            pool = seg_c or cands
            chosen = pool[-1] if pool else None
            if seg_c:
                detail["from"] = "final_segment"
        else:  # first
            chosen = cands[0] if cands else None
    if chosen is not None:
        detail["value"] = chosen.value if not chosen.is_range else [chosen.value, chosen.hi]
        detail["unit"] = chosen.unit
        detail["rel_err"] = round(q_err(chosen), 5)
    ok = chosen is not None and passes(chosen)
    if not ok and wrong_unit:
        detail["wrong_unit"] = True
    detail["pass"] = ok
    return {"score": 1.0 if ok else 0.0, "method": "numeric", "detail": detail}


# --------------------------------------------------------------------------------------
# rule: exact
# --------------------------------------------------------------------------------------

def _norm_exact(s: str, case: bool = False) -> str:
    t = normalise(s).replace("`", "").replace("*", "")
    t = re.sub(r"\s+", " ", t).strip().strip(".,;:!?\"'()[] ")
    return t if case else t.lower()


_CHOICE_PATS = [
    re.compile(r"answer\s*(?:is|:)?\s*(?:option\s*)?\(?\s*([A-H])\s*\)?(?![A-Za-z])", re.I),
    re.compile(r"(?:option|choice)\s*\(?([A-H])\)?(?![A-Za-z])", re.I),
    re.compile(r"^\W*\(?([A-H])\)?(?:[.):\s]|$)"),
]


def _extract_choice(text: str) -> str | None:
    seg = final_segment(text)
    for src in ([seg] if seg is not None else []) + [text]:
        s = normalise(src).strip()
        if re.fullmatch(r"\W*\(?([A-Ha-h])\)?\W*", s):
            return re.sub(r"\W", "", s).upper()
        hits = []
        for p in _CHOICE_PATS:
            hits += [(m.start(), m.group(1).upper()) for m in p.finditer(s)]
        if hits:
            return max(hits)[1]
    return None


def grade_exact(text: str, g: dict) -> dict:
    case = bool(g.get("case_sensitive", False))
    answers = g["answers"]
    match = g.get("match", "final")
    detail: dict = {"match": match}
    if match == "choice":
        got = _extract_choice(text)
        ok = got is not None and got in {a.strip().upper() for a in answers}
        detail["got"] = got
    elif match == "contains":
        t = _norm_exact(text, case)
        hit = next((a for a in answers
                    if re.search(r"(?<!\w)" + re.escape(_norm_exact(a, case)) + r"(?!\w)", t)), None)
        ok = hit is not None
        detail["got"] = hit
    else:
        if match == "full":
            got = text
        else:  # final
            seg = final_segment(text)
            if seg is None:
                lines = [ln for ln in text.splitlines() if ln.strip()]
                seg = lines[-1] if lines else ""
            got = seg.strip().splitlines()[0] if seg.strip() else ""
        got_n = _norm_exact(got, case)
        ok = any(got_n == _norm_exact(a, case) for a in answers)
        detail["got"] = got_n[:200]
    detail["pass"] = ok
    return {"score": 1.0 if ok else 0.0, "method": "exact", "detail": detail}


# --------------------------------------------------------------------------------------
# rule: rubric
# --------------------------------------------------------------------------------------

def _pats(c: dict, key: str) -> list[str]:
    ps = c[key]
    return [re.escape(p) for p in ps] if c.get("literal") else list(ps)


def _criterion(text: str, norm: str, c: dict) -> tuple[bool, object]:
    flags = 0 if c.get("case_sensitive") else re.IGNORECASE
    if "numeric" in c:
        r = grade_numeric(text, c["numeric"])
        return r["detail"]["pass"], r["detail"]
    if "any" in c:
        hit = next((p for p in _pats(c, "any") if re.search(p, norm, flags)), None)
        return hit is not None, hit
    if "all" in c:
        miss = [p for p in _pats(c, "all") if not re.search(p, norm, flags)]
        return not miss, (miss or None)
    if "none" in c:
        hit = next((p for p in _pats(c, "none") if re.search(p, norm, flags)), None)
        return hit is None, hit
    raise ValueError(f"criterion has no check: {c}")


def grade_rubric(text: str, g: dict) -> dict:
    norm = normalise(text)
    crits = g["criteria"]
    met, rows = [], []
    for i, c in enumerate(crits):
        ok, info = _criterion(text, norm, c)
        met.append(ok)
        rows.append({"id": c.get("id", str(i)), "met": ok, "info": info})
    weights = [float(c.get("weight", 1.0)) for c in crits]
    frac = sum(w for w, m in zip(weights, met) if m) / sum(weights)
    mode = g.get("mode", "all")
    n_met = sum(met)
    if mode == "all":
        ok = all(met)
    elif mode == "any":
        ok = any(met)
    elif mode == "k_of_n":
        ok = n_met >= int(g["k"])
    elif mode == "weighted":
        ok = frac >= float(g["threshold"]) - 1e-12
    else:
        raise ValueError(f"unknown rubric mode {mode!r}")
    score = round(frac, 6) if mode == "weighted" else (1.0 if ok else 0.0)
    detail = {"pass": ok, "mode": mode, "met": n_met, "n": len(crits), "frac": round(frac, 4),
              "criteria": rows}
    return {"score": score, "method": "rubric", "detail": detail}


# --------------------------------------------------------------------------------------
# schema validation
# --------------------------------------------------------------------------------------

def _validate_numeric(g: dict, where: str) -> list[str]:
    errs = []
    if not isinstance(g.get("value"), (int, float)) or isinstance(g.get("value"), bool):
        errs.append(f"{where}: numeric needs a number 'value'")
    u = g.get("unit") or ""
    if u not in ("", "none") and u not in UNITS:
        errs.append(f"{where}: unit {u!r} not in {UNITS} (or '' for any, 'none' for unitless)")
    if "rel_tol" not in g and "abs_tol" not in g:
        errs.append(f"{where}: numeric needs rel_tol and/or abs_tol")
    if g.get("pick", "final") not in ("final", "any", "first"):
        errs.append(f"{where}: pick must be final|any|first")
    if g.get("ranges", "strict") not in ("strict", "endpoints", "contains"):
        errs.append(f"{where}: ranges must be strict|endpoints|contains")
    if g.get("sign", "strict") not in ("strict", "ignore"):
        errs.append(f"{where}: sign must be strict|ignore")
    return errs


def validate_item(item: dict) -> list[str]:
    """Return a list of schema errors (empty when the item is valid)."""
    iid = item.get("id", "?")
    errs = []
    for k in ("id", "category", "messages"):
        if k not in item:
            errs.append(f"{iid}: missing {k!r}")
    msgs = item.get("messages") or []
    if not msgs or msgs[-1].get("role") != "user":
        errs.append(f"{iid}: messages must end with a user turn")
    g = item.get("grading")
    if g is None:
        return errs  # no grading block: judge-only item
    t = g.get("type")
    if t not in GRADING_TYPES:
        return errs + [f"{iid}: grading.type {t!r} not in {GRADING_TYPES}"]
    if t == "numeric":
        errs += _validate_numeric(g, iid)
    elif t == "exact":
        if not g.get("answers") or not all(isinstance(a, str) for a in g["answers"]):
            errs.append(f"{iid}: exact needs a non-empty list of string 'answers'")
        if g.get("match", "final") not in ("final", "full", "contains", "choice"):
            errs.append(f"{iid}: exact match must be final|full|contains|choice")
    elif t == "rubric":
        crits = g.get("criteria") or []
        if not crits:
            errs.append(f"{iid}: rubric needs criteria")
        mode = g.get("mode", "all")
        if mode not in ("all", "any", "k_of_n", "weighted"):
            errs.append(f"{iid}: rubric mode must be all|any|k_of_n|weighted")
        if mode == "k_of_n" and not (isinstance(g.get("k"), int) and 1 <= g["k"] <= len(crits)):
            errs.append(f"{iid}: k_of_n needs integer k in 1..n")
        if mode == "weighted" and not isinstance(g.get("threshold"), (int, float)):
            errs.append(f"{iid}: weighted needs a threshold in 0..1")
        for j, c in enumerate(crits):
            keys = [k for k in ("any", "all", "none", "numeric") if k in c]
            if len(keys) != 1:
                errs.append(f"{iid}: criterion {j} needs exactly one of any|all|none|numeric")
                continue
            if keys[0] == "numeric":
                errs += _validate_numeric(c["numeric"], f"{iid} criterion {j}")
            else:
                for p in c[keys[0]]:
                    try:
                        re.compile(re.escape(p) if c.get("literal") else p)
                    except re.error as e:
                        errs.append(f"{iid}: criterion {j} bad regex {p!r}: {e}")
            if float(c.get("weight", 1.0)) < 0:
                errs.append(f"{iid}: criterion {j} negative weight")
    elif t == "judge":
        if g.get("rubric") is not None and not isinstance(g["rubric"], str):
            errs.append(f"{iid}: judge rubric must be text")
    return errs


def load_eval(path: str | Path) -> dict[str, dict]:
    items: dict[str, dict] = {}
    errs: list[str] = []
    with open(path) as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            it = json.loads(line)
            errs += validate_item(it)
            if it.get("id") in items:
                errs.append(f"line {n}: duplicate id {it['id']!r}")
            items[it.get("id")] = it
    if errs:
        raise ValueError(f"invalid eval file {path}:\n  " + "\n  ".join(errs))
    return items


# --------------------------------------------------------------------------------------
# grading entry points
# --------------------------------------------------------------------------------------

def is_correct(grade: dict) -> bool:
    """True when the grade is a pass (rules: all required checks met; judge: verdict correct)."""
    return bool((grade.get("detail") or {}).get("pass"))


def grade_answer(item: dict, answer_text: str, judge=None) -> dict:
    """Grade one answer (reasoning block excluded) against one eval item.

    Returns {"score": float in 0..1 or None, "method": exact|numeric|rubric|judge|ungraded,
    "detail": {...,"pass": bool}}. `judge` is a sweep.judge.Judge or None (judge off).
    """
    g = item.get("grading") or {"type": "judge"}
    t = g.get("type")
    text = strip_reasoning(answer_text or "")
    if t in RULE_TYPES:
        if not text:
            return {"score": 0.0, "method": t, "detail": {"pass": False, "reason": "empty answer"}}
        return {"exact": grade_exact, "numeric": grade_numeric, "rubric": grade_rubric}[t](text, g)
    if t != "judge":
        raise ValueError(f"{item.get('id')}: unknown grading type {t!r}")
    if judge is None:
        return {"score": None, "method": "ungraded", "detail": {"reason": "judge off"}}
    if not text:
        return {"score": 0.0, "method": "judge", "detail": {"pass": False, "reason": "empty answer"}}
    try:
        v = judge.grade(item, text)
    except JudgeError as e:
        return {"score": None, "method": "ungraded",
                "detail": {"reason": "judge failed", "error": str(e)[:500]}}
    return {"score": float(v["score"]), "method": "judge",
            "detail": {"pass": v["verdict"] == "correct", "verdict": v["verdict"],
                       "reason": v.get("reason", ""), "judge": judge.model,
                       "attempts": v.get("attempts", 1), "cached": v.get("cached", False)}}


def _grade_record(rec: dict, idx: int, items: dict, judge) -> dict:
    qid = rec.get("question_id")
    item = items.get(qid)
    row = {"question_id": qid, "seed": rec.get("seed"), "record_idx": idx}
    if item is None:
        row.update(score=None, method="ungraded", detail={"reason": "question not in eval file"})
        return row
    row["category"] = item.get("category")
    if rec.get("error"):
        row.update(score=0.0, method=(item.get("grading") or {}).get("type", "judge"),
                   detail={"pass": False, "reason": "request failed", "error": str(rec["error"])[:300]})
        return row
    ans = rec.get("answer_text")
    if isinstance(ans, list):  # several samples for one question (e.g. best-of-n, pref)
        gs = [grade_answer(item, a, judge) for a in ans]
        scores = [g["score"] for g in gs if g["score"] is not None]
        methods = {g["method"] for g in gs}
        row.update(score=(sum(scores) / len(scores)) if scores else None,
                   method=methods.pop() if len(methods) == 1 else "mixed",
                   detail={"pass": all(is_correct(g) for g in gs), "samples": gs})
        return row
    g = grade_answer(item, ans or "", judge)
    if not (ans or "").strip() and rec.get("error"):
        g["detail"]["error"] = str(rec["error"])[:300]
    row.update(g)
    return row


def grade_records(records: list[dict], items: dict[str, dict], judge=None,
                  workers: int = 1) -> list[dict]:
    """Grade records ({"question_id","answer_text",...}); order is kept."""
    if workers <= 1 or judge is None:
        return [_grade_record(r, i, items, judge) for i, r in enumerate(records)]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(lambda p: _grade_record(p[1], p[0], items, judge), enumerate(records)))


# --------------------------------------------------------------------------------------
# run directories
# --------------------------------------------------------------------------------------

class GradeRefusal(RuntimeError):
    """Grading refused (incomplete run, judge/no-judge mix, self-judging)."""


def _load_json(p: Path) -> dict | None:
    try:
        return json.loads(p.read_text())
    except FileNotFoundError:
        return None


def resolve_path(p: str | Path) -> Path:
    """Resolve an eval path written on another machine (rowdy vs laptop) to this checkout."""
    p = Path(p)
    if p.exists():
        return p
    if not p.is_absolute() and (REPO_ROOT / p).exists():
        return REPO_ROOT / p
    parts = p.parts
    if REPO_ROOT.name in parts:
        cand = REPO_ROOT.joinpath(*parts[parts.index(REPO_ROOT.name) + 1:])
        if cand.exists():
            return cand
    raise FileNotFoundError(f"eval file not found: {p}")


def results_tree(run_dir: Path) -> Path:
    """results/runs/<config_id>/<kind>-<stamp>/ -> results/runs; otherwise the parent dir."""
    run_dir = run_dir.resolve()
    if run_dir.parent.parent.name == "runs":
        return run_dir.parent.parent
    return run_dir.parent


def _run_complete(meta: dict | None) -> bool:
    if meta is None:
        return True  # nothing to say otherwise; records.jsonl is the run's output
    if meta.get("complete") is False:
        return False
    return any(meta.get(k) for k in ("end", "end_utc", "ended", "end_time", "finished"))


def models_under_test(run_dir: Path, meta: dict | None, records: list[dict]) -> set[str]:
    """Every model name this run (and every other config in its results tree) was serving."""
    names: set[str] = set()
    for k in ("model", "config_id", "ckpt_key", "checkpoint", "checkpoint_path", "ckpt_path",
              "served_model_name", "model_path", "hf_id"):
        v = (meta or {}).get(k)
        if isinstance(v, str) and v:
            names.add(v)
    for r in records[:1]:
        if r.get("config_id"):
            names.add(r["config_id"])
    run_dir = run_dir.resolve()
    tree = results_tree(run_dir)
    if tree.name == "runs":
        names.update(d.name for d in tree.iterdir() if d.is_dir())
    else:
        names.add(run_dir.parent.name)
    return names


def _existing_modes(tree: Path, skip: set[Path]) -> dict[str, list[str]]:
    modes: dict[str, list[str]] = {}
    skip = {Path(s).resolve() for s in skip}
    for p in tree.rglob("grades_meta.json"):
        if p.parent.resolve() in skip:
            continue
        m = _load_json(p) or {}
        key = m.get("judge") or "off"
        modes.setdefault(key, []).append(str(p.parent))
    return modes


def _eval_path_from_meta(meta: dict | None) -> str | None:
    for k in ("eval_file", "eval_path", "eval"):
        v = (meta or {}).get(k)
        if isinstance(v, str) and v:
            return v
    return None


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _atomic_write(p: Path, text: str) -> None:
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, p)


def grade_run(run_dir: str | Path, eval_path: str | Path | None = None, judge=None,
              force: bool = False, allow_incomplete: bool = False, workers: int = 4,
              tree: Path | None = None, batch: set[Path] | None = None) -> dict:
    """Grade one run directory; returns the grades_meta dict. Raises GradeRefusal.

    `batch` lists run dirs being (re)graded in the same call; their old grades do not count
    against the judge-on/off guard, so a whole tree can be switched in one call."""
    run_dir = Path(run_dir)
    rec_path = run_dir / "records.jsonl"
    if not rec_path.exists():
        raise FileNotFoundError(f"{rec_path} not found")
    meta = _load_json(run_dir / "run_meta.json")
    if not allow_incomplete and not _run_complete(meta):
        raise GradeRefusal(f"{run_dir}: run_meta.json is incomplete or has no end time; the run is not finished "
                           "(the grader and judge run only after a run; --allow-incomplete overrides)")
    ep = eval_path or _eval_path_from_meta(meta)
    if not ep:
        raise ValueError(f"{run_dir}: no --eval given and run_meta.json has no eval_file")
    ep = resolve_path(ep)
    sha = _sha256(ep)
    for key, actual in (("eval_sha256", sha), ("eval_sha256_16", sha[:16])):
        expected = (meta or {}).get(key)
        if expected and expected != actual:
            raise GradeRefusal(f"{run_dir}: eval fingerprint mismatch ({key}); "
                               "the eval file changed since this run was measured")
    items = load_eval(ep)
    if items and not any(it.get("grading") for it in items.values()):
        raise GradeRefusal(f"{run_dir}: {ep} has no `grading` blocks (old-schema eval file?), so "
                           "every answer would come back ungraded. Pass --eval with a file in the "
                           "evals/README.md schema, e.g. evals/placeholder.jsonl.")
    records = [json.loads(ln) for ln in rec_path.read_text().splitlines() if ln.strip()]

    if judge is not None:
        try:
            assert_not_under_test(judge.identities(), models_under_test(run_dir, meta, records))
        except SelfJudgeError as e:
            raise GradeRefusal(f"{run_dir}: {e}") from None

    tree = Path(tree) if tree else results_tree(run_dir)
    mode = judge.model if judge is not None else "off"
    others = {k: v for k, v in _existing_modes(tree, {run_dir} | set(batch or ())).items() if k != mode}
    if others and not force:
        lines = [f"  judge={k}: {len(v)} run(s), e.g. {v[0]}" for k, v in others.items()]
        raise GradeRefusal(f"{tree} already holds grades made with a different judge setting "
                           f"than this one (judge={mode}):\n" + "\n".join(lines) +
                           "\nThe judge is on or off for the whole sweep; regrade those runs the "
                           "same way, or pass --force to mix anyway.")

    rows = grade_records(records, items, judge=judge, workers=workers)
    _atomic_write(run_dir / "grades.jsonl", "".join(json.dumps(r) + "\n" for r in rows))

    graded = [r for r in rows if r["score"] is not None]
    by_method: dict[str, int] = {}
    by_cat: dict[str, list[float]] = {}
    for r in rows:
        by_method[r["method"]] = by_method.get(r["method"], 0) + 1
        if r["score"] is not None:
            by_cat.setdefault(r.get("category") or "?", []).append(r["score"])
    gm = {
        "judge": judge.model if judge is not None else None,
        "judge_url": judge.base_url if judge is not None else None,
        "judge_served_root": getattr(judge, "served_root", None) if judge is not None else None,
        "judge_prompt_version": getattr(judge, "prompt_version", None) if judge is not None else None,
        "rules_version": RULES_VERSION,
        "eval_file": str(ep),
        "eval_sha256": sha,
        "eval_sha256_mismatch": False,
        "n_records": len(rows),
        "n_graded": len(graded),
        "n_ungraded": len(rows) - len(graded),
        "n_pass": sum(1 for r in rows if is_correct(r)),
        "mean_score": (sum(r["score"] for r in graded) / len(graded)) if graded else None,
        "by_method": by_method,
        "by_category": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_cat.items())},
        "missing_items": sorted(set(items) - {r.get("question_id") for r in records}),
        "unknown_questions": sorted({r["question_id"] for r in rows
                                     if r["detail"].get("reason") == "question not in eval file"}),
        "forced_mix": bool(others),
        "graded_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%S"),
    }
    _atomic_write(run_dir / "grades_meta.json", json.dumps(gm, indent=2) + "\n")
    return gm


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sweep.grade", description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dirs", nargs="+", type=Path, help="run directories holding records.jsonl")
    ap.add_argument("--eval", dest="eval_path", help="eval JSONL (default: run_meta.json eval_file)")
    ap.add_argument("--judge", help="judge model name as served (turns the LLM judge on)")
    ap.add_argument("--judge-url", help="OpenAI-compatible base URL of the judge, e.g. http://host:8000/v1")
    ap.add_argument("--judge-api-key-env", default="JUDGE_API_KEY",
                    help="env var holding the judge API key (default JUDGE_API_KEY; empty is fine for vLLM)")
    ap.add_argument("--judge-max-tokens", type=int, default=1024)
    ap.add_argument("--judge-extra", default=None,
                    help='JSON merged into every judge request body, e.g. \'{"chat_template_kwargs":{"enable_thinking":false}}\'')
    ap.add_argument("--judge-cache", default=None,
                    help="JSONL cache of judge verdicts (default <results tree>/judge_cache.jsonl; 'none' disables)")
    ap.add_argument("--workers", type=int, default=4, help="parallel judge requests")
    ap.add_argument("--tree", type=Path, default=None,
                    help="results tree checked by the judge-on/off guard (default: inferred)")
    ap.add_argument("--force", action="store_true", help="allow mixing judge-on and judge-off grades in one tree")
    ap.add_argument("--allow-incomplete", action="store_true", help="grade a run whose run_meta has no end time")
    a = ap.parse_args(argv)

    if bool(a.judge) != bool(a.judge_url):
        ap.error("--judge and --judge-url go together")
    judge = None
    if a.judge:
        from sweep.judge import Judge
        cache = a.judge_cache
        if cache is None:
            cache = str((a.tree or results_tree(a.run_dirs[0])) / "judge_cache.jsonl")
        judge = Judge(a.judge, a.judge_url, api_key=os.environ.get(a.judge_api_key_env) or None,
                      max_tokens=a.judge_max_tokens,
                      extra_body=json.loads(a.judge_extra) if a.judge_extra else None,
                      cache_path=None if cache == "none" else cache)
        judge.probe()
    rc = 0
    for rd in a.run_dirs:
        try:
            gm = grade_run(rd, a.eval_path, judge=judge, force=a.force,
                           allow_incomplete=a.allow_incomplete, workers=a.workers, tree=a.tree,
                           batch=set(a.run_dirs))
        except GradeRefusal as e:
            print(f"REFUSED {e}", file=sys.stderr)
            rc = max(rc, 2)
            continue
        except Exception as e:  # keep grading the other runs
            print(f"ERROR {rd}: {type(e).__name__}: {e}", file=sys.stderr)
            rc = max(rc, 1)
            continue
        ms = gm["mean_score"]
        print(f"{rd}: n={gm['n_records']} graded={gm['n_graded']} pass={gm['n_pass']} "
              f"mean={'-' if ms is None else f'{ms:.3f}'} judge={gm['judge'] or 'off'} "
              f"{gm['by_method']}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
