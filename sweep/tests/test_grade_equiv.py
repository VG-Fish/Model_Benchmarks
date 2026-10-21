"""evals/placeholder.jsonl + sweep.grade must give the same verdicts as quant_compare/checks.py.

Data: every stored answer under quant_qlora/quant_compare/runs/*/client_raw.json, graded
against its own item, plus every stored answer and every QLoRA generation/reference text under
quant_qlora/qlora graded against all 24 items (cross-grading gives many failing cases too).
"""
import glob
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sweep.grade import grade_answer, load_eval  # noqa: E402

QC = ROOT / "quant_qlora/quant_compare"


@pytest.fixture(scope="module")
def checks():
    if not (QC / "checks.py").exists():
        pytest.skip("quant_compare/checks.py not present")
    spec = importlib.util.spec_from_file_location("qc_checks", QC / "checks.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def old_items():
    return {json.loads(ln)["id"]: json.loads(ln) for ln in open(QC / "eval_set.jsonl") if ln.strip()}


@pytest.fixture(scope="module")
def new_items():
    return load_eval(ROOT / "evals/placeholder.jsonl")


def stored_answers():
    out = []
    for f in sorted(glob.glob(str(QC / "runs/*/client_raw.json"))):
        d = json.load(open(f))
        for ph, p in d["phases"].items():
            out += [(r["id"], r["answer"]) for r in p["requests"] if r.get("answer")]
    return out


def other_texts():
    out = []
    files = sorted(set(glob.glob(str(ROOT / "quant_qlora/qlora/*/*/generations.jsonl")) +
                       glob.glob(str(ROOT / "quant_qlora/qlora/outputs/*/eval/generations.jsonl"))))
    for f in files:
        for ln in open(f):
            d = json.loads(ln)
            if isinstance(d.get("reference"), str):
                out.append(d["reference"])
            for k in ("base", "adapter"):
                if isinstance(d.get(k), dict) and d[k].get("text"):
                    out.append(d[k]["text"])
    return out


def test_same_ids_and_messages(old_items, new_items):
    assert list(old_items) == list(new_items)
    for k in old_items:
        assert old_items[k]["messages"] == new_items[k]["messages"]
        assert old_items[k]["category"] == new_items[k]["category"]


def test_stored_answers_same_verdicts(checks, old_items, new_items):
    ans = stored_answers()
    if not ans:
        pytest.skip("no stored quant_compare generations")
    diffs = []
    for qid, a in ans:
        old = checks.run_checks(a, old_items[qid]["checks"])["pass"]
        g = grade_answer(new_items[qid], a)
        if old != g["detail"]["pass"] or g["score"] != (1.0 if old else 0.0):
            diffs.append((qid, old, g))
    print(f"\nchecks.py equivalence on stored answers: {len(ans) - len(diffs)}/{len(ans)} agree")
    assert not diffs, diffs[:5]


def test_cross_graded_same_verdicts(checks, old_items, new_items):
    texts = [a for _, a in stored_answers()] + other_texts()
    if not texts:
        pytest.skip("no stored generations")
    n = n_pass = 0
    diffs = []
    for i, a in enumerate(texts):
        fingerprint = hashlib.sha256(a.encode()).hexdigest()
        for qid, it in old_items.items():
            old = checks.run_checks(a, it["checks"])["pass"]
            new = grade_answer(new_items[qid], a)["detail"]["pass"]
            n += 1
            n_pass += old
            # This stored RC-filter explanation contains \frac{1}{1 + j\omega RC},
            # not a gain of 11. Legacy brace deletion invented 11 during cross-grading.
            expected = False if (qid == "numeric_02_noninverting_gain"
                                and fingerprint == "da5f803662523b8ea05dbad5370e6f311b1caae53100745c4e7f44f11cbae78d") else old
            if expected != new:
                diffs.append((i, qid, old, new))
    print(f"\ncross-graded: {n - len(diffs)}/{n} agree ({n_pass} checks.py passes)")
    assert not diffs, diffs[:10]


SELF_TEST = [  # checks.py's own self-test cases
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


@pytest.mark.parametrize("text,value,unit,want", SELF_TEST)
def test_checks_self_test_cases(checks, text, value, unit, want):
    it = {"id": "s", "category": "t", "messages": [{"role": "user", "content": "q"}],
          "grading": {"type": "numeric", "value": value, "unit": unit, "rel_tol": 0.03,
                      "pick": "any", "ranges": "endpoints"}}
    assert checks.check_numeric(text, value, unit, 0.03)["pass"] is want
    assert grade_answer(it, text)["detail"]["pass"] is want
