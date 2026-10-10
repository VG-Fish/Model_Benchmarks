"""Auto-checks for eval_set.jsonl answers (numeric-with-tolerance and keyword groups).

numeric: every number in the answer is extracted together with an optional SI prefix and
unit, converted to base units, and the check passes if any value with the right unit is
within rel_tol of the reference. LaTeX ($47\\,\\text{ms}$, 4.7 \\times 10^{-2}) and
Unicode (µ, Ω, −, ×) are normalised first.
keywords: every group needs at least one case-insensitive regex match.
"""
from __future__ import annotations

import math
import re

_PREFIX = {"p": 1e-12, "n": 1e-9, "u": 1e-6, "µ": 1e-6, "μ": 1e-6, "m": 1e-3,
           "": 1.0, "k": 1e3, "K": 1e3, "M": 1e6, "G": 1e9}

# unit spelling -> canonical unit
_UNITS = {
    "s": "s", "sec": "s", "secs": "s", "second": "s", "seconds": "s",
    "hz": "Hz",
    "v": "V", "vpp": "V", "vp": "V", "vpk": "V", "vrms": "V", "volt": "V", "volts": "V",
    "a": "A", "amp": "A", "amps": "A",
    "ω": "ohm", "ohm": "ohm", "ohms": "ohm",
    "w": "W", "watt": "W", "watts": "W",
    "f": "F",
}

_LATEX_SUBS = [
    (r"\\(?:text|mathrm|mathit|textrm|operatorname|mbox)\s*\{([^{}]*)\}", r" \1 "),
    (r"\\Omega", "Ω"), (r"\\mu\s*", "µ"), (r"\\times", "×"), (r"\\cdot", "×"),
    (r"\\approx", "≈"), (r"\\sim", "≈"), (r"\\,|\\;|\\!|\\ |~", " "),
    (r"\\left|\\right", ""), (r"\\frac", " "), (r"\$", " "), (r"\\\(|\\\)|\\\[|\\\]", " "),
    (r"\*\*", " "),
]


def normalise(text: str) -> str:
    t = text
    for pat, rep in _LATEX_SUBS:
        t = re.sub(pat, rep, t)
    t = t.replace("{", "").replace("}", "")
    t = t.replace("−", "-").replace("–", "-").replace("⁻", "-")
    t = t.replace("Ω", " Ω").replace("kΩ", "k Ω")  # make "4.7kΩ" tokenisable either way
    sup = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
    t = t.translate(sup)
    return t


_NUM = r"(?<![\w.])(-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?|-?\.\d+)"
_EXP = r"(?:\s*(?:[eE]\s*([-+]?\d+)|(?:×|x|\*)\s*10\s*\^?\s*([-+]?\d+)))?"
_UNIT = (r"(?:\s*(p|n|u|µ|μ|m|k|K|M|G)?\s?"
         r"(Hz|hz|Ω|[Oo]hms?|Vpp|Vp|Vpk|Vrms|[Vv]olts?|V|[Aa]mps?|A|W|[Ww]atts?|F|sec(?:onds?|s)?|s)(?![A-Za-z]))?")
_TOKEN = re.compile(_NUM + _EXP + _UNIT)


def extract_quantities(text: str) -> list[tuple[float, str]]:
    """Return (value_in_base_units, canonical_unit or '') for every number in text."""
    out = []
    t = normalise(text)
    for m in _TOKEN.finditer(t):
        raw, e1, e2, prefix, unit = m.groups()
        try:
            v = float(raw.replace(",", ""))
        except ValueError:
            continue
        exp = e1 or e2
        if exp:
            v *= 10 ** int(exp)
        canon = ""
        if unit:
            u = unit.lower()
            canon = _UNITS.get(u, _UNITS.get(u.rstrip("s"), ""))
            if prefix:
                # "m" before "s"/"Hz"/"V"/"A"/"W"/"Ω" is milli; "M" mega
                v *= _PREFIX[prefix]
        out.append((v, canon))
        # a bare "k" (e.g. "4.7k") without unit: treat as kilo-ohm-ish dimensionless x1000 too
        if not unit and prefix:
            pass
    # catch "4.7k" / "10k" style without the unit symbol (common for resistors)
    for m in re.finditer(r"(?<![\w.])(\d+(?:\.\d+)?)\s?([kKM])(?![A-Za-z])", t):
        out.append((float(m.group(1)) * _PREFIX[m.group(2)], "ohm"))
    return out


def check_numeric(answer: str, value: float, unit: str, rel_tol: float, allow_abs: bool = False) -> dict:
    qs = extract_quantities(answer)
    best = None
    for v, u in qs:
        if unit and u != unit:
            continue
        cand = abs(v) if allow_abs else v
        if value == 0:
            ok = abs(cand) <= rel_tol
        else:
            ok = math.isclose(cand, value, rel_tol=rel_tol)
        err = abs(cand - value) / abs(value) if value else abs(cand)
        if best is None or err < best[1]:
            best = (v, err)
        if ok:
            return {"pass": True, "matched": v, "rel_err": round(err, 5)}
    return {"pass": False, "closest": None if best is None else best[0],
            "rel_err": None if best is None else round(best[1], 5)}


def check_keywords(answer: str, groups: list[list[str]]) -> dict:
    t = normalise(answer)
    hits, missing = [], []
    for g in groups:
        found = next((p for p in g if re.search(p, t, flags=re.IGNORECASE)), None)
        (hits if found else missing).append(found or g)
    return {"pass": not missing, "groups_hit": len(hits), "groups_total": len(groups),
            "missing": missing}


def run_checks(answer: str, checks: list[dict]) -> dict:
    results = []
    for c in checks:
        if c["type"] == "numeric":
            r = check_numeric(answer, c["value"], c["unit"], c["rel_tol"], c.get("allow_abs", False))
        elif c["type"] == "keywords":
            r = check_keywords(answer, c["groups"])
        else:
            raise ValueError(c["type"])
        r["type"] = c["type"]
        results.append(r)
    return {"pass": all(r["pass"] for r in results), "details": results}


if __name__ == "__main__":  # quick self-test
    cases = [
        ("Not quite: τ = RC = 10 kΩ × 4.7 µF = 47 ms.", 0.047, "s", True),
        (r"$\tau = 47\,\text{ms}$", 0.047, "s", True),
        (r"$\tau = 4.7 \times 10^{-2}\text{ s}$", 0.047, "s", True),
        ("τ = 0.047 s", 0.047, "s", True),
        ("τ = 4.7 ms", 0.047, "s", False),
        ("The gain is 1 + Rf/Rg = 1 + 10 = **11**", 11.0, "", True),
        ("so Vout = 12 V × 5k/(10k+5k) = 4 V", 4.0, "V", True),
        ("Vout ≈ 4.0V", 4.0, "V", True),
        ("Vout = 6 V", 4.0, "V", False),
        ("f_c = 1/(2π·1.6 kΩ·100 nF) ≈ 995 Hz (about 1 kHz)", 994.7, "Hz", True),
        (r"$f_c \approx 1\,\text{kHz}$", 994.7, "Hz", True),
        ("You need (5 − 2.0)/0.015 = 200 Ω; use a 220 Ω standard part.", 200.0, "ohm", True),
        ("R = 200Ω", 200.0, "ohm", True),
        ("R = 200 ohms", 200.0, "ohm", True),
        ("f = 1.44/((1k + 2·10k)·10 µF) ≈ 6.86 Hz", 6.857, "Hz", True),
        ("τ = 3.3 kΩ × 0.22 µF = 0.726 ms", 0.000726, "s", True),
        ("τ = 726 µs", 0.000726, "s", True),
        ("τ = 726 us", 0.000726, "s", True),
        ("Output 3 Vpp", 3.0, "V", True),
    ]
    bad = 0
    for text, val, unit, want in cases:
        got = check_numeric(text, val, unit, 0.03)["pass"]
        flag = "ok " if got == want else "BAD"
        bad += got != want
        print(f"{flag} want={want!s:5} got={got!s:5} {text}")
    print("keywords:", check_keywords("Use non-blocking (<=) in clocked blocks", [[r"non-?blocking"], [r"clocked"]]))
    raise SystemExit(1 if bad else 0)
