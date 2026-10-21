"""Rule grading: numeric parsing, exact, rubric, schema validation."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sweep.grade import (extract_quantities, final_segment, grade_answer, is_correct,  # noqa: E402
                         strip_reasoning, validate_item)

MSG = [{"role": "user", "content": "q"}]


def item(grading, iid="x"):
    return {"id": iid, "category": "t", "messages": MSG, "grading": grading}


def num(value, unit, tol=0.02, **kw):
    return item({"type": "numeric", "value": value, "unit": unit, "rel_tol": tol, **kw})


def passes(it, text):
    return grade_answer(it, text)["detail"]["pass"]


# ---------------------------------------------------------------- quantity parsing

@pytest.mark.parametrize("text,value,unit", [
    ("R = 4.7 kΩ", 4700, "ohm"),
    ("R = 4.7kΩ", 4700, "ohm"),
    ("R = 4700 ohm", 4700, "ohm"),
    ("R = 4700 ohms", 4700, "ohm"),
    ("R = 4,700 Ω", 4700, "ohm"),
    ("use 4.7 kohm", 4700, "ohm"),
    ("use 4.7 kilohms", 4700, "ohm"),
    ("a 4k7 resistor", 4700, "ohm"),
    ("a 4.7k resistor", 4700, "ohm"),
    (r"$R = 4.7\,\mathrm{k\Omega}$", 4700, "ohm"),
    ("R = 4.7 kΩ", 4700, "ohm"),            # Unicode OHM SIGN
    ("2.2 MΩ", 2.2e6, "ohm"),
    ("τ = 47 ms", 0.047, "s"),
    ("τ = 47ms", 0.047, "s"),
    ("τ = 726 µs", 726e-6, "s"),
    ("τ = 726 μs", 726e-6, "s"),
    ("τ = 726 us", 726e-6, "s"),
    ("τ = 4.7e-2 s", 0.047, "s"),
    ("τ = 4.7E-2 s", 0.047, "s"),
    ("τ = 4.7 × 10^-2 s", 0.047, "s"),
    ("τ = 4.7×10⁻² s", 0.047, "s"),
    (r"$\tau = 4.7 \times 10^{-2}\,\text{s}$", 0.047, "s"),
    ("C = 100 nF", 1e-7, "F"),
    ("C = 0.1 µF", 1e-7, "F"),
    ("f = 1.59 kHz", 1590, "Hz"),
    ("f = 2 MHz", 2e6, "Hz"),
    ("I = 15 mA", 0.015, "A"),
    ("Vout = 3.3V", 3.3, "V"),
    ("3 Vpp", 3, "V"),
    ("12 VDC", 12, "V"),
    ("gain of 20 dB", 20, "dB"),
    ("duty cycle 75%", 75, "%"),
    ("phase 45°", 45, "deg"),
    ("ω = 6283 rad/s", 6283, "rad/s"),
    ("9600 baud", 9600, "bps"),
    ("L = 10 mH", 0.01, "H"),
    ("P = 0.25 W", 0.25, "W"),
])
def test_quantity_units_and_prefixes(text, value, unit):
    qs = extract_quantities(text)
    assert any(q.unit == unit and abs(q.value - value) <= 1e-9 * max(1, abs(value)) for q in qs), qs


def test_negative_numbers_and_hyphens():
    qs = extract_quantities("Vout = −5 V, and V2 = -3.3 V")
    assert [(q.value, q.unit) for q in qs if q.unit == "V"] == [(-5.0, "V"), (-3.3, "V")]
    # a hyphen inside a word or between numbers is not a minus sign
    assert all(q.value > 0 for q in extract_quantities("Rule 5-S in room B-114"))


@pytest.mark.parametrize("text,lo,hi", [
    ("between 4.5 and 5 V", 4.5, 5.0),
    ("4.5–5 V", 4.5, 5.0),
    ("4.5-5 V", 4.5, 5.0),
    ("4.5 to 5 V", 4.5, 5.0),
    ("4.5 V to 5 V", 4.5, 5.0),
    ("10–20 ms", 0.010, 0.020),
])
def test_ranges_parse_as_one_quantity(text, lo, hi):
    rs = [q for q in extract_quantities(text) if q.is_range]
    assert len(rs) == 1 and rs[0].unit in ("V", "s")
    assert rs[0].value == pytest.approx(lo) and rs[0].hi == pytest.approx(hi)


def test_spaced_minus_is_not_a_range():
    assert not any(q.is_range for q in extract_quantities("Vout = 9 - 5 V = 4 V"))


def test_plus_minus_tolerance():
    qs = extract_quantities("τ = 47 ± 1 ms")
    assert [(round(q.value, 6), q.unit) for q in qs] == [(0.047, "s")]


# ---------------------------------------------------------------- numeric grading

def test_numeric_prefix_and_unit_equivalents():
    it = num(4700, "ohm")
    for t in ["Use 4.7 kΩ.", "Use 4700 ohm.", "Use 4.7k.", "Use 4k7.", "Use 4,700 Ω."]:
        assert passes(it, t), t


def test_final_latex_prefix_is_used_instead_of_an_earlier_wrong_estimate():
    text = r"The estimate of 750 Ω is incorrect. Final answer: $3 \text{ k}\Omega$"
    result = grade_answer(num(3000, "ohm", tol=0.01), text)
    assert result["score"] == 1.0
    assert result["detail"]["value"] == 3000
    assert result["detail"]["from"] == "final_segment"


@pytest.mark.parametrize("text,value,unit", [
    (r"Final answer: $3 \mathrm{k}\Omega$", 3000, "ohm"),
    (r"Final answer: $47 \text{m}\text{s}$", 0.047, "s"),
    (r"Final answer: $100 \text{n}\mathrm{F}$", 1e-7, "F"),
    (r"Final answer: $1.5 \mathrm{M}\Omega$", 1.5e6, "ohm"),
    (r"Final answer: $1.5 \mathrm{m}\Omega$", 0.0015, "ohm"),
])
def test_latex_wrappers_preserve_si_prefix_scale(text, value, unit):
    assert passes(num(value, unit, tol=0.01), text)


@pytest.mark.parametrize("text", [
    r"Final answer: $3 \text{m}\Omega$",
    r"Final answer: $3 \text{M}\Omega$",
    r"Final answer: $3000 \text{m}\Omega$",
    r"Final answer: $3 \text{k}\mathrm{V}$",
])
def test_latex_wrappers_do_not_accept_wrong_prefixes_or_units(text):
    assert not passes(num(3000, "ohm", tol=0.01), text)


def test_numeric_wrong_prefix_wrong_unit_wrong_sign():
    assert not passes(num(0.047, "s"), "τ = 4.7 ms")          # prefix slip
    r = grade_answer(num(0.047, "s"), "The answer is 47 mV")  # right digits, wrong unit
    assert not r["detail"]["pass"] and r["detail"].get("wrong_unit") is True
    assert not passes(num(-5, "V"), "Vout = 5 V")             # wrong sign
    assert not passes(num(5, "V"), "Vout = -5 V")
    assert passes(num(-5, "V"), "Vout = −5 V")
    assert passes(num(5, "V", sign="ignore"), "Vout = -5 V")
    assert not passes(num(4.0, "V"), "Vout = 4.0")            # unit missing


def test_numeric_tolerances():
    assert passes(num(994.7, "Hz", tol=0.03), "f ≈ 1 kHz")
    assert not passes(num(994.7, "Hz", tol=0.003), "f ≈ 1 kHz")
    assert passes(item({"type": "numeric", "value": 3.3, "unit": "V", "abs_tol": 0.05}), "3.34 V")
    assert passes(item({"type": "numeric", "value": 0, "unit": "V", "rel_tol": 0.01}), "0.005 V")
    assert not passes(item({"type": "numeric", "value": 0, "unit": "V", "rel_tol": 0.01}), "0.5 V")


@pytest.mark.parametrize("text", [
    "Final answer: 1e309 V",
    "Final answer: -1e309 V",
    "Final answer: 1e-999 V",
    "Final answer: 47 mV to 1e309 V",
    "Work: 47 mV. Final answer: 1e309 V",
])
def test_out_of_range_numeric_answers_are_incorrect(text):
    for value in (0, 0.047):
        result = grade_answer(num(value, "V", ranges="contains"), text)
        assert result["score"] == 0.0 and result["detail"]["pass"] is False


@pytest.mark.parametrize("text,value,unit", [
    ("Final answer: 0.1e309 V", 1e308, "V"),
    ("Final answer: 1e-320 A", 1e-320, "A"),
    ("Final answer: 1e-308 pA", 1e-320, "A"),
    ("Final answer: 0e-999 V", 0, "V"),
    (r"Final answer: $4.7 \times 10^{-2}\,\mathrm{s}$", 0.047, "s"),
])
def test_representable_scientific_answers_keep_their_units(text, value, unit):
    assert passes(num(value, unit), text)


def test_real_rl_answer_is_not_rejected_by_its_latex_fraction_explanation():
    # Qwen3.5-4B's correct 100 us answer previously acquired a spurious exponent of -3470.
    text = r"""You have identified the correct formula for the time constant in a series RL circuit: $\tau = \frac{L}{R}$.

However, you mentioned using $R/L$, which is actually the reciprocal of the time constant (often denoted as $\alpha$ or $1/\tau$).

Let's calculate the correct value using your given parameters:
*   Inductance ($L$) = $47 \text{ mH} = 47 \times 10^{-3} \text{ H}$
*   Resistance ($R$) = $470 \text{ }\Omega$

$$ \tau = \frac{47 \times 10^{-3}}{470} = 1 \times 10^{-4} \text{ s} $$

This converts to $100 \text{ }\mu\text{s}$.

Final answer: 100 us"""
    result = grade_answer(num(0.0001, "s", tol=0.01), text)
    assert result["score"] == 1.0
    assert result["detail"]["value"] == pytest.approx(0.0001)
    assert result["detail"]["from"] == "final_segment"


@pytest.mark.parametrize("text,values", [
    (r"\frac{47 \times 10^{-3}}{470}", [0.047, 470.0]),
    (r"\frac{2.2 \times 10^{3}}{1000}", [2200.0, 1000.0]),
    (r"{12}{34}", [12.0, 34.0]),
])
def test_latex_group_boundaries_do_not_join_independent_numeric_tokens(text, values):
    # A denominator or adjacent group must not become digits of the preceding exponent/number.
    assert [quantity.value for quantity in extract_quantities(text)] == pytest.approx(values)


def test_transfer_function_fraction_does_not_invent_an_amplifier_gain_of_eleven():
    # Removing braces once joined the numerator and denominator into a spurious numeric 11.
    assert not passes(num(11.0, "", tol=0.01, pick="any"),
                      r"The RC transfer function is $\frac{1}{1 + j\omega RC}$.")


def test_numeric_unit_any_and_none():
    assert passes(num(11, ""), "The gain is 1 + 10 = **11**")
    assert passes(num(11, "", pick="any"), "gain 11 V/V")
    assert passes(num(11, "none"), "The gain is 11.")
    assert not passes(num(11, "none"), "The gain is 11 dB.")


def test_numeric_pick_final_first_any():
    text = "If R were 2.2 kΩ, τ would be 103 ms. With 10 kΩ, τ = 47 ms."
    assert passes(num(0.047, "s"), text)                       # final (default)
    assert not passes(num(0.047, "s", pick="first"), text)
    assert passes(num(0.103, "s", pick="first"), text)
    assert passes(num(0.103, "s", pick="any"), text)
    # final prefers the final-answer segment over later numbers
    t2 = "**Final answer:** τ = 47 ms.\n\nCheck: a 10% resistor could give up to 52 ms."
    assert passes(num(0.047, "s"), t2)
    t3 = r"So $\boxed{4\,\text{V}}$; the unloaded value would have been 6 V."
    assert passes(num(4.0, "V"), t3)
    assert not passes(num(4.0, "V", pick="any"), "Vout = 6 V")


def test_numeric_ranges_policies():
    t = "Expect between 3.9 and 4.1 V."
    assert not passes(num(4.0, "V"), t)                        # strict: 2.5 % ends > 2 %
    assert passes(num(4.0, "V", tol=0.03), t)
    assert passes(num(4.0, "V", ranges="contains"), t)
    assert not passes(num(4.0, "V", ranges="contains"), "Expect 5–6 V.")
    assert passes(num(4.0, "V", ranges="endpoints", pick="any"), "Expect 4–6 V.")
    assert not passes(num(4.0, "V"), "Expect 4–6 V.")


def test_numeric_reasoning_block_is_ignored():
    it = num(0.047, "s")
    assert not passes(it, "<think>τ = 47 ms</think>I can't say.")
    assert passes(it, "<think>let me think: 4.7 ms?</think>τ = 47 ms")
    assert strip_reasoning("blah</think> answer") == "answer"


def test_empty_answer_scores_zero():
    g = grade_answer(num(1, "V"), "   ")
    assert g == {"score": 0.0, "method": "numeric", "detail": {"pass": False, "reason": "empty answer"}}


def test_final_segment():
    assert final_segment(r"blah \boxed{\frac{1}{2}} x") == r"\frac{1}{2}"
    assert final_segment("work...\nThe answer is 5 V.").strip() == "5 V."
    assert final_segment("no marker here") is None


# ---------------------------------------------------------------- exact

def ex(answers, **kw):
    return item({"type": "exact", "answers": answers, **kw})


def test_exact_final_full_contains():
    it = ex(["non-blocking"])
    assert passes(it, "Use these in clocked blocks.\n**Answer:** Non-blocking.")
    assert passes(it, "Explanation...\nNon-blocking")
    assert not passes(it, "Non-blocking.\nActually, blocking.")
    assert passes(ex(["42"], match="full"), "  42. ")
    assert not passes(ex(["42"], match="full"), "It is 42.")
    assert passes(ex(["pull-up resistor"], match="contains"), "Add a Pull-up Resistor to pin 2.")
    assert not passes(ex(["pull-up"], match="contains"), "add a pull-upper")
    assert not passes(ex(["ABC"], case_sensitive=True, match="contains"), "abc")


@pytest.mark.parametrize("text,ok", [
    ("The answer is (B).", True),
    ("**B**", True),
    ("B", True),
    ("Option B is right because ...", True),
    ("A) is wrong. The answer is B.", True),
    ("The answer is C.", False),
    ("I think it's (a) at first, but the answer is (B).", True),
])
def test_exact_choice(text, ok):
    assert passes(ex(["B"], match="choice"), text) is ok


# ---------------------------------------------------------------- rubric

def rub(criteria, **kw):
    return item({"type": "rubric", "criteria": criteria, **kw})


C3 = [{"id": "a", "any": ["pull[- ]?up"]}, {"id": "b", "any": ["pull[- ]?down"]},
      {"id": "c", "any": ["float"], "weight": 2}]


def test_rubric_modes_and_weights():
    t = "Add a pull-up resistor; the pin is floating."
    assert grade_answer(rub(C3), t)["score"] == 0.0                      # all
    assert grade_answer(rub(C3, mode="any"), t)["score"] == 1.0
    assert grade_answer(rub(C3, mode="k_of_n", k=2), t)["score"] == 1.0
    assert grade_answer(rub(C3, mode="k_of_n", k=3), t)["score"] == 0.0
    g = grade_answer(rub(C3, mode="weighted", threshold=0.7), t)
    assert g["score"] == pytest.approx(0.75) and g["detail"]["pass"] is True
    g = grade_answer(rub(C3, mode="weighted", threshold=0.8), t)
    assert g["score"] == pytest.approx(0.75) and g["detail"]["pass"] is False
    assert g["detail"]["met"] == 2 and g["detail"]["n"] == 3


def test_rubric_all_none_literal_case_numeric():
    t = "Use a 10 kΩ pull-up; τ = 47 ms. (Use <= in clocked blocks.)"
    assert passes(rub([{"all": ["pull-up", "clocked"]}]), t)
    assert not passes(rub([{"all": ["pull-up", "flip-flop"]}]), t)
    assert passes(rub([{"none": ["pull-down"]}]), t)
    assert not passes(rub([{"none": ["pull-up"]}]), t)
    assert passes(rub([{"any": ["<= in"], "literal": True}]), t)
    assert not passes(rub([{"any": ["USE"], "case_sensitive": True}]), t)
    assert passes(rub([{"numeric": {"value": 0.047, "unit": "s", "rel_tol": 0.02}},
                       {"any": ["pull"]}]), t)
    assert not passes(rub([{"numeric": {"value": 0.47, "unit": "s", "rel_tol": 0.02}}]), t)


def test_rubric_regex_sees_normalised_text():
    # LaTeX and Unicode are normalised before regexes run
    assert passes(rub([{"any": [r"50\s*(Ω|ohm)"]}]), r"set it to $50\,\Omega$")
    assert passes(rub([{"any": [r"v\+\s*=\s*v-"]}]), "V+ = V−")


# ---------------------------------------------------------------- judge items without a judge

def test_judge_items_are_ungraded_when_judge_off():
    g = grade_answer(item({"type": "judge", "rubric": "r"}), "anything")
    assert g["score"] is None and g["method"] == "ungraded"
    g = grade_answer({"id": "y", "category": "t", "messages": MSG}, "anything")
    assert g["method"] == "ungraded"
    assert not is_correct(g)


# ---------------------------------------------------------------- validation

@pytest.mark.parametrize("grading,frag", [
    ({"type": "nope"}, "grading.type"),
    ({"type": "numeric", "value": "1", "rel_tol": 0.1}, "number 'value'"),
    ({"type": "numeric", "value": 1, "unit": "volts", "rel_tol": 0.1}, "unit"),
    ({"type": "numeric", "value": 1, "unit": "V"}, "rel_tol"),
    ({"type": "numeric", "value": 1, "unit": "V", "rel_tol": 0.1, "pick": "last"}, "pick"),
    ({"type": "exact", "answers": []}, "answers"),
    ({"type": "rubric", "criteria": []}, "criteria"),
    ({"type": "rubric", "criteria": [{"any": ["("]}]}, "bad regex"),
    ({"type": "rubric", "criteria": [{"any": ["a"], "none": ["b"]}]}, "exactly one"),
    ({"type": "rubric", "mode": "k_of_n", "criteria": [{"any": ["a"]}]}, "k_of_n"),
    ({"type": "rubric", "mode": "weighted", "criteria": [{"any": ["a"]}]}, "threshold"),
])
def test_validation_errors(grading, frag):
    errs = validate_item(item(grading))
    assert errs and any(frag in e for e in errs), errs


def test_placeholder_set_is_valid():
    from sweep.grade import load_eval
    items = load_eval(Path(__file__).resolve().parents[2] / "evals/placeholder.jsonl")
    assert len(items) == 24
    assert {it["grading"]["type"] for it in items.values()} == {"numeric", "rubric"}
