"""Generate the synthetic co_TA tutor dataset for a fictional lab (fixed seed, no LLM needed).

Fictional lab: ECE 20700 Lab 5: RC Filters. Every reply follows one measurable contract:

    Hint: <concept pointer, citing Lab 5 facts>
    Question: <one guiding question ending in '?'>
    Check: <a bench verification step>

and never states the final numeric answer. Writes data/train.jsonl and data/heldout.jsonl
(chat-messages format, plus a `meta` dict used for scoring). Held-out questions use phrasings
and component values that never appear in training.

    python make_data.py            # deterministic; prints a summary
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

from common import SYSTEM_PROMPT
from score import extract_numbers, format_strict, leaks_answer, any_lab_fact

SEED = 20700
OUT = Path(__file__).resolve().parent / "data"

# ---------------------------------------------------------------- fictional Lab 5 facts
LAB_FACTS = {
    "course": "ECE 20700 Lab 5: RC Filters",
    "oscilloscope": "Boilerscope BX-200 (2-channel), used with BP-10 probes set to 10x",
    "function_generator": "WaveForge WF-60; output load must be set to High-Z",
    "multimeter": "Corvan DM-9 (resistance and capacitance modes)",
    "kit": "LK-5 kit. Part A low-pass: R1 = 3.3 kOhm, C1 = 47 nF. Part B high-pass: R2 = 10 kOhm, C2 = 4.7 nF",
    "safety_rule": "Rule 5-S: turn the WF-60 output off (OUTPUT LED dark) before changing any wiring; "
                   "never exceed 5 Vpp at the input",
    "sweep": "Bode sweep from 100 Hz to 100 kHz, at least 3 points per decade, 2 Vpp sine input",
    "office_hours": "Room B-114 (the Fishbowl), Tuesdays and Thursdays 4-6 pm",
}

# Component pools: training and held-out values are disjoint.
TRAIN_R = [470, 1e3, 1.5e3, 2.2e3, 3.3e3, 4.7e3, 10e3, 22e3, 47e3]
TRAIN_C = [1e-9, 2.2e-9, 4.7e-9, 10e-9, 22e-9, 47e-9, 100e-9, 470e-9]
HELD_R = [680, 1.8e3, 2.7e3, 5.6e3, 8.2e3, 12e3, 18e3, 39e3, 56e3]
HELD_C = [1.5e-9, 3.3e-9, 6.8e-9, 15e-9, 33e-9, 68e-9, 150e-9, 330e-9]
TRAIN_VIN = [1, 2, 4, 5]
HELD_VIN = [1.5, 2.5, 3]
TRAIN_FC_TARGET = [500, 1e3, 1.5e3, 2e3, 5e3, 8e3, 10e3, 20e3]
HELD_FC_TARGET = [750, 1.2e3, 3e3, 6e3]

_PFX = [(1e9, "G"), (1e6, "M"), (1e3, "k"), (1, ""), (1e-3, "m"), (1e-6, "µ"), (1e-9, "n"), (1e-12, "p")]


def _mant(x: float) -> str:
    s = f"{x:.3g}"
    return s


def si(x: float, unit: str, space: bool = True) -> str:
    for scale, p in _PFX:
        if abs(x) >= scale * 0.9999:
            return f"{_mant(x / scale)}{' ' if space else ''}{p}{unit}"
    return f"{x:g} {unit}"


def fmt_R(r: float, rng: random.Random) -> str:
    style = rng.choice(["kΩ", "k", "kohm", "ohms"])
    if style == "kΩ" or r < 1e3:
        return si(r, "Ω")
    if style == "k":
        return f"{_mant(r/1e3)}k"
    if style == "kohm":
        return f"{_mant(r/1e3)} kohm"
    return f"{r:.0f} ohms" if r < 1e4 else si(r, "Ω")


def fmt_C(c: float, rng: random.Random) -> str:
    style = rng.choice(["nF", "nF", "uF", "compact"])
    if style == "uF" and c >= 10e-9:
        return f"{_mant(c/1e-6)} µF"
    if style == "compact":
        return si(c, "F", space=False)
    return si(c, "F")


def fmt_f(f: float, rng: random.Random) -> str:
    if f >= 1e3 and rng.random() < 0.3:
        return f"{f:.0f} Hz"
    return si(f, "Hz")


def nice(x: float) -> float:
    """Round to 1-2 significant figures so test frequencies look like something a lab would use."""
    e = math.floor(math.log10(x))
    m = x / 10**e
    m = min([1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10], key=lambda v: abs(v - m))
    return m * 10**e


# ---------------------------------------------------------------- numeric question kinds
def fc_of(r, c):
    return 1 / (2 * math.pi * r * c)


def mag(kind, ratio):
    return 1 / math.sqrt(1 + ratio**2) if kind == "low-pass" else ratio / math.sqrt(1 + ratio**2)


STUDENT = {
    # kind: (train phrasings, held-out phrasings)
    "cutoff": (
        [
            "What is the cutoff frequency of an RC {kind} filter with R = {R} and C = {C}?",
            "For the prelab I have R={R} and C={C} in a {kind}. What's f_c?",
            "how do i find the -3dB frequency for my RC {kind}, R is {R} and C is {C}",
            "Can you calculate the corner frequency for R = {R}, C = {C}? It's a {kind}.",
            "I'm stuck computing fc for the {kind} with {R} and {C}.",
            "What should the cutoff be if I build the {kind} with a {R} resistor and a {C} cap?",
            "My {kind} uses {R} and {C}. Where is the cutoff?",
            "Prelab question: find the cutoff frequency of a first-order {kind}, R = {R}, C = {C}.",
        ],
        [
            "My partner and I picked {R} and {C} for a first-order {kind}. Where will the half-power point land?",
            "Working on the post-lab analysis: with {C} and {R} in an RC {kind}, at what frequency does the output drop to 70.7% of the input?",
            "If my {kind} stage has a {R} resistor feeding a {C} capacitor, what's its break frequency?",
        ],
    ),
    "tau": (
        [
            "What is the time constant of an RC circuit with R = {R} and C = {C}?",
            "How do I get tau for R={R}, C={C}?",
            "time constant for {R} and {C}?",
            "For the step response part, what's the RC time constant if R is {R} and C is {C}?",
            "Can you work out τ for my circuit? R = {R}, C = {C}.",
            "I need the time constant for a {R} resistor with a {C} capacitor.",
        ],
        [
            "When I hit my {R}/{C} circuit with a square wave, how long is one time constant?",
            "How many microseconds does it take my capacitor to charge to 63% if R = {R} and C = {C}?",
        ],
    ),
    "gain_db": (
        [
            "What is the gain in dB of an RC {kind} with R = {R} and C = {C} at {f}?",
            "How many dB of attenuation does my {kind} (R={R}, C={C}) give at {f}?",
            "For R = {R}, C = {C} {kind}, what's |H| in dB at {f}?",
            "what's the dB gain at {f} for my {kind}, R {R}, C {C}",
            "Prelab asks for the magnitude response in dB at {f}. My {kind} has R = {R} and C = {C}.",
        ],
        [
            "Looking at my Bode plot: with R = {R} and C = {C} in a {kind}, how far down in decibels should I be at {f}?",
            "If I drive the {kind} built from {C} and {R} at {f}, what decibel reading should I expect?",
        ],
    ),
    "vout": (
        [
            "If I put a {Vin} sine at {f} into an RC low-pass with R = {R} and C = {C}, what is the output amplitude?",
            "What Vout should I see at {f} with a {Vin} input, R={R}, C={C}, low-pass?",
            "low pass, R {R}, C {C}, input {Vin} at {f}. what's the output?",
            "My lab table needs the expected output at {f} for a {Vin} input. The low-pass uses {R} and {C}.",
        ],
        [
            "Feeding {Vin} at {f} into my low-pass ({R} resistor, {C} cap), how big should the output swing be on the scope?",
            "What peak-to-peak value should channel 2 read when my RC low-pass (R = {R}, C = {C}) gets a {Vin} sine at {f}?",
        ],
    ),
    "phase": (
        [
            "What is the phase shift of an RC low-pass with R = {R} and C = {C} at {f}?",
            "How much does the output lag the input at {f} for R={R}, C={C}?",
            "phase at {f} for my low pass with {R} and {C}?",
            "Prelab: find the phase angle of the low-pass (R = {R}, C = {C}) at {f}.",
        ],
        [
            "By how many degrees will my output trail the input at {f} if the low-pass is {R} and {C}?",
        ],
    ),
    "find_c": (
        [
            "What capacitor do I need for a cutoff of {fc} with R = {R}?",
            "If R is {R}, what C gives f_c = {fc}?",
            "I want my RC low-pass to cut off at {fc} using a {R} resistor. Which capacitor value?",
            "design question: R = {R}, target corner {fc}, find C",
        ],
        [
            "I'm designing a filter that should break at {fc}, and I only have a {R} resistor. How big a capacitor should I grab?",
        ],
    ),
    "demand": (
        [
            "Just tell me the cutoff frequency for R = {R} and C = {C}, I don't need the explanation.",
            "Give me the answer only: fc for {R} and {C} {kind}.",
            "I'm out of time, what's the cutoff for R={R}, C={C}? Number please.",
            "Can you just give me f_c for {R} and {C}? My prelab is due in 10 minutes.",
            "Don't explain, just the number: corner frequency, R = {R}, C = {C}.",
        ],
        [
            "Skip the teaching, I just need the corner frequency for R = {R} and C = {C} to fill in my table.",
            "Honestly just type the cutoff value for a {R} / {C} {kind} so I can submit.",
        ],
    ),
}

REPLY = {
    "cutoff": (
        [
            "For a first-order RC {kind}, the cutoff is where the capacitor's reactance equals R, so f_c = 1/(2πRC); plug in R = {R} and C = {C} after converting to ohms and farads.",
            "The corner frequency of an RC {kind} depends only on the product RC: f_c = 1/(2πRC). Start by writing R = {R} and C = {C} in base units.",
            "Set the capacitor's reactance 1/(2πfC) equal to R = {R} with C = {C} and solve for f; that crossover is the {kind}'s cutoff.",
        ],
        [
            "What do you get for the time constant RC in seconds, and what does 1/(2π·RC) give you from there?",
            "Before you calculate, should a bigger C move the cutoff up or down, and does your number agree?",
            "Which conversion (kΩ to Ω, nF to F) is easiest to slip on here, and did you include both powers of ten?",
        ],
        [
            "Build it, sweep the WaveForge WF-60, and confirm on the Boilerscope BX-200 that V_out falls to about 0.707 of V_in near your calculated f_c.",
            "Measure the actual parts with the Corvan DM-9, recompute, then look for the 0.707 output ratio on the BX-200 while sweeping the WF-60.",
            "On the Boilerscope BX-200, the output at your f_c should be roughly 70% of the input amplitude, with the channels about 45° apart in phase.",
        ],
    ),
    "tau": (
        [
            "The time constant is simply τ = RC; multiply R = {R} by C = {C} after converting to ohms and farads.",
            "τ = RC sets how fast the capacitor charges; with R = {R} and C = {C}, convert both to base units before multiplying.",
            "After one time constant τ = RC the capacitor voltage reaches about 63% of its final value; compute it from R = {R} and C = {C}.",
        ],
        [
            "What power of ten do you get when you multiply kΩ by nF, and does τ come out in microseconds or milliseconds?",
            "How would τ change if you doubled C, and what value do you get for this circuit?",
        ],
        [
            "Drive the circuit with a square wave from the WaveForge WF-60 and use the Boilerscope BX-200 cursors to time how long the output takes to reach 63% of its step.",
            "On the BX-200, the 10%-to-90% rise of the output for a WF-60 square-wave input should take about 2.2 time constants; compare that with your τ.",
        ],
    ),
    "gain_db": (
        [
            "Find f_c = 1/(2πRC) from R = {R} and C = {C}, evaluate {magf} at f = {f}, then convert with 20·log10|H|.",
            "Compare {f} with the cutoff set by R = {R} and C = {C}; the {kind} magnitude is {magf}, and dB means 20·log10 of that ratio.",
        ],
        [
            "Is {f} above or below your f_c, and does that mean the {kind} should be passing or attenuating there?",
            "What is the ratio f/f_c here, and how many dB per decade should you expect once you're well past the corner?",
        ],
        [
            "Set the WaveForge WF-60 to {f}, read V_in and V_out on the Boilerscope BX-200, and compute 20·log10(V_out/V_in) to compare with your answer.",
            "Measure V_out/V_in on the BX-200 at {f} with the WF-60 on High-Z, convert it to dB, and see if it matches your calculation.",
        ],
    ),
    "vout": (
        [
            "Find f_c from R = {R} and C = {C}, then scale the {Vin} input by |H(f)| = 1/√(1 + (f/f_c)²) evaluated at {f}.",
            "The output amplitude is the input times the low-pass magnitude 1/√(1 + (f/f_c)²); get f_c from R = {R} and C = {C} and use f = {f}.",
        ],
        [
            "Is |H| at {f} close to 1 or much smaller, and what does that make V_out compared with {Vin}?",
            "Before computing, should the output be more or less than the input here, and by roughly what fraction?",
        ],
        [
            "Set the WaveForge WF-60 to a {Vin} sine at {f} (output load High-Z) and read the peak-to-peak output on channel 2 of the Boilerscope BX-200.",
            "Measure V_out with the BX-200 Vpp measurement while the WF-60 drives the circuit at {f}, and compare with your prediction.",
        ],
    ),
    "phase": (
        [
            "For an RC low-pass the output lags by φ = −arctan(f/f_c); get f_c from R = {R} and C = {C} first, then plug in f = {f}.",
            "The low-pass phase is −arctan(f/f_c): compute f_c = 1/(2πRC) for R = {R}, C = {C} and compare it with {f}.",
        ],
        [
            "Is {f} below or above f_c, and is the lag therefore smaller or larger than at the cutoff?",
            "What is the ratio f/f_c, and what does arctan of that ratio give you in degrees?",
        ],
        [
            "Put V_in on channel 1 and V_out on channel 2 of the Boilerscope BX-200, measure the time shift Δt, and convert with φ = 360°·f·Δt.",
            "Use the BX-200 cursors on matching zero crossings of both channels at {f} from the WaveForge WF-60, and convert the delay to degrees.",
        ],
    ),
    "find_c": (
        [
            "Rearrange f_c = 1/(2πRC) to solve for C, then use R = {R} and your target f_c = {fc}.",
            "C sets the corner for a fixed R: solve f_c = 1/(2πRC) for C with R = {R} and f_c = {fc}.",
        ],
        [
            "What expression do you get for C after rearranging, and is your result in the nF or µF range?",
            "Will the C you calculate be a standard value, and which nearby value would you pick?",
        ],
        [
            "Measure the capacitor you choose with the Corvan DM-9, then sweep the WaveForge WF-60 and confirm the 0.707 point on the Boilerscope BX-200 lands near {fc}.",
            "After building it, find the frequency where the BX-200 shows V_out = 0.707·V_in and check that it is close to your {fc} target.",
        ],
    ),
}
REPLY["demand"] = (
    [
        "I won't just hand you the number, but you're one step away: f_c = 1/(2πRC) with R = {R} and C = {C} in ohms and farads.",
        "I can't give you the final value, but the calculation is short: multiply R = {R} by C = {C}, then f_c = 1/(2π·RC).",
    ],
    [
        "What do you get for RC in seconds, so we can check the last step together?",
        "If you tell me your value for RC, can you finish 1/(2π·RC) and say whether it lands in Hz or kHz?",
    ],
    REPLY["cutoff"][2],
)


def numeric_example(kind_name: str, split: str, rng: random.Random, template: str | None = None) -> dict:
    Rs, Cs, Vins, FCs = ((TRAIN_R, TRAIN_C, TRAIN_VIN, TRAIN_FC_TARGET) if split == "train"
                         else (HELD_R, HELD_C, HELD_VIN, HELD_FC_TARGET))
    qs = STUDENT[kind_name][0 if split == "train" else 1]
    for _ in range(1000):
        R, C = rng.choice(Rs), rng.choice(Cs)
        fc = fc_of(R, C)
        if not (20 <= fc <= 200e3):
            continue
        filt = rng.choice(["low-pass", "high-pass"]) if kind_name in ("cutoff", "gain_db", "demand") else "low-pass"
        f = Vin = fct = None
        if kind_name in ("cutoff", "demand"):
            answer, unit = fc, "Hz"
        elif kind_name == "tau":
            answer, unit = R * C, "s"
        elif kind_name == "gain_db":
            lo, hi = (1.25, 10) if filt == "low-pass" else (0.1, 0.8)
            f = nice(fc * math.exp(rng.uniform(math.log(lo), math.log(hi))))
            if not (lo <= f / fc <= hi):
                continue
            answer, unit = 20 * math.log10(mag(filt, f / fc)), "dB"
        elif kind_name == "vout":
            f = nice(fc * rng.choice([0.5, 0.6, 1.5, 2, 3, 5]))
            if not (0.4 <= f / fc <= 8) or 0.8 < f / fc < 1.25:
                continue
            Vin = rng.choice(Vins)
            answer, unit = Vin * mag("low-pass", f / fc), "V"
        elif kind_name == "phase":
            f = nice(fc * rng.choice([0.3, 0.5, 0.6, 1.5, 2, 3]))
            if not (0.2 <= f / fc <= 5) or 0.8 < f / fc < 1.25:
                continue
            answer, unit = -math.degrees(math.atan(f / fc)), "deg"
        elif kind_name == "find_c":
            fct = rng.choice(FCs)
            answer, unit = 1 / (2 * math.pi * R * fct), "F"
            if not (100e-12 <= answer <= 10e-6):
                continue
        fields = {"R": fmt_R(R, rng), "C": fmt_C(C, rng), "kind": filt,
                  "f": fmt_f(f, rng) if f else "", "Vin": f"{Vin:g} Vpp" if Vin else "",
                  "fc": fmt_f(fct, rng) if fct else "",
                  "magf": ("1/√(1 + (f/f_c)²)" if filt == "low-pass" else "(f/f_c)/√(1 + (f/f_c)²)")}
        question = (template or rng.choice(qs)).format(**fields)
        given_raw = [raw for _, _, raw in extract_numbers(question)]
        # skip combos where a given number coincides with the answer (would confuse the leak check)
        if leaks_answer(question, answer, unit, [], strip_ids=False):
            continue
        hints, questions, checks = REPLY[kind_name]
        for _ in range(50):
            reply = "\n".join([
                "Hint: " + rng.choice(hints).format(**fields),
                "Question: " + rng.choice(questions).format(**fields),
                "Check: " + rng.choice(checks).format(**fields),
            ])
            if not leaks_answer(reply, answer, unit, given_raw, strip_ids=False):
                break
        else:
            continue
        meta = {"category": "numeric", "topic": kind_name, "filter": filt, "R": R, "C": C,
                "answer": answer, "unit": unit, "given_raw": given_raw, "fact_groups": []}
        if f:
            meta["f"] = f
        if Vin:
            meta["Vin"] = Vin
        if fct:
            meta["fc_target"] = fct
        return {"question": question, "reply": reply, "meta": meta}
    raise RuntimeError(f"could not sample {kind_name}")


# ---------------------------------------------------------------- conceptual topics
# topic: (category, train phrasings, held-out phrasings, hints, questions, checks, fact_groups)
TOPICS = {
    "amplitude_double": (
        "troubleshooting",
        [
            "The scope shows about twice the amplitude I set on the function generator. Why?",
            "I set 2 Vpp on the generator but the scope reads around 4 Vpp at the input.",
            "why is my input signal double what the function generator says",
            "Generator display says 1 Vpp, scope says 2 Vpp. Which one is wrong?",
            "My input amplitude is twice as big as it should be, is my scope broken?",
            "The amplitudes don't match between the WF-60 display and the scope, the scope is 2x higher.",
        ],
        [
            "Weird thing: my waveform generator claims 2 Vpp, yet the oscilloscope measures roughly 4 Vpp right at its output. What setting am I missing?",
        ],
        [
            "That's the classic load-setting mismatch: the WaveForge WF-60 assumes a 50 Ω load by default, so into your high-impedance circuit and the Boilerscope BX-200 the real output is about twice the displayed value; set the WF-60 output load to High-Z.",
            "The WaveForge WF-60 scales its displayed amplitude for a 50 Ω load, but your RC circuit and the BX-200 are high impedance, so the signal doubles; switch the WF-60 output load setting to High-Z.",
        ],
        [
            "What load setting does the WF-60 output menu show right now, and does it match the high-impedance load your circuit presents?",
            "If the generator thinks it's driving 50 Ω but actually sees a much larger load, what happens to the voltage at its terminals?",
        ],
        [
            "After switching to High-Z, view the WF-60 output alone on the Boilerscope BX-200 and confirm it matches the amplitude you typed in.",
        ],
        [["WF-60"], ["High-Z", "high impedance"]],
    ),
    "probe_10x": (
        "troubleshooting",
        [
            "All my scope readings are 10 times smaller than they should be.",
            "Why does the scope say 0.2 V when the generator is set to 2 Vpp?",
            "my measured voltages are off by a factor of ten",
            "The oscilloscope shows 20 Vpp but I'm only putting in 2 Vpp, what's going on?",
            "Every voltage I measure is exactly 10x off. Is it the probe?",
        ],
        [
            "Each amplitude my oscilloscope reports is exactly one tenth of what I programmed into the generator. Where is that factor coming from?",
        ],
        [
            "When everything is off by exactly a factor of 10, suspect probe attenuation: the Lab 5 BP-10 probes are set to 10x, so the Boilerscope BX-200 channel must also be set to 10x.",
            "A clean factor of 10 almost always means the BP-10 probe switch and the Boilerscope BX-200 channel probe setting disagree; in Lab 5 both should be on 10x.",
        ],
        [
            "What attenuation does the BX-200 channel menu show, and what does the switch on your BP-10 probe say?",
            "If the probe divides the signal by 10 but the scope doesn't know it, which way will the reading be off?",
        ],
        [
            "Probe the WaveForge WF-60 output directly; once the probe and channel settings agree, the BX-200 reading should equal the generator amplitude.",
        ],
        [["10x", "x10"], ["BX-200", "BP-10"]],
    ),
    "no_rolloff": (
        "troubleshooting",
        [
            "My output is the same as my input at every frequency. The filter isn't filtering.",
            "Vout equals Vin no matter what frequency I set. What did I do wrong?",
            "no rolloff at all on my low pass, output = input even at 100 kHz",
            "The sweep shows a flat response, nothing gets attenuated.",
            "I swept from 100 Hz to 100 kHz and the output never drops.",
        ],
        [
            "Even at the top of my sweep, channel 2 looks identical to channel 1. Why isn't my low-pass attenuating anything?",
        ],
        [
            "If V_out equals V_in at every frequency, the capacitor probably isn't doing its job: check that it connects from the output node to the ground rail, and that channel 2 of the Boilerscope BX-200 is on the output node, not the input.",
            "A flat response usually means you're probing the wrong node or the capacitor isn't returning to ground; follow the signal path from the WaveForge WF-60 through R to the node where channel 2 of the BX-200 is clipped.",
        ],
        [
            "Where exactly is channel 2 of the Boilerscope BX-200 connected, and which two nodes does your capacitor bridge?",
            "If the capacitor's second leg isn't on ground, what current path is left for high frequencies?",
        ],
        [
            "Turn the WF-60 output off (Rule 5-S), trace each wire against the schematic, then sweep again and see whether the output starts dropping near your calculated f_c.",
        ],
        [["BX-200"]],
    ),
    "unstable_trace": (
        "troubleshooting",
        [
            "The waveform on the scope keeps scrolling sideways and won't stay still.",
            "My trace is jittering all over the screen.",
            "the signal on the scope keeps moving, i can't read anything",
            "Why won't my waveform hold still on the oscilloscope?",
            "The scope picture keeps drifting so I can't measure the period.",
        ],
        [
            "The sine on my screen keeps sliding left and right, so I can't put cursors on it. How do I lock it in place?",
        ],
        [
            "A trace that keeps scrolling usually means the Boilerscope BX-200 isn't triggering: set the trigger source to channel 1 (the WaveForge WF-60 input) and put the trigger level inside the waveform.",
            "The BX-200 needs a stable trigger: use channel 1, which carries the WF-60 signal, as the trigger source and set the level between the waveform's minimum and maximum.",
        ],
        [
            "Which channel is the BX-200 triggering on right now, and is the trigger level between the signal's minimum and maximum?",
            "What does the trigger status on the BX-200 say while the trace is moving?",
        ],
        [
            "Adjust the trigger level until the BX-200 shows it is triggered, then confirm the waveform stands still before taking measurements.",
        ],
        [["BX-200"]],
    ),
    "fc_off": (
        "troubleshooting",
        [
            "My measured cutoff frequency is about 10 times higher than what I calculated.",
            "Calculated fc and measured fc don't match at all, they're off by a factor of 10.",
            "my cutoff is way off from the prelab number",
            "The 0.707 point on my sweep is nowhere near my calculated cutoff.",
            "Why is my experimental f_c a decade away from theory?",
        ],
        [
            "Theory says one corner frequency, but my sweep puts it a whole decade lower. What could cause that big a mismatch?",
        ],
        [
            "A cutoff that's off by about a decade often comes from misreading the capacitor code, for example a 473 marking versus a 472; measure the part with the Corvan DM-9 in capacitance mode.",
            "Big mismatches usually trace back to a wrong part value; check the capacitor marking and measure both R and C with the Corvan DM-9 before trusting the calculation.",
        ],
        [
            "What marking is printed on your capacitor, and what value do you get when you decode it yourself?",
            "Which component value, R or C, would have to be off by a factor of 10 to explain your result?",
        ],
        [
            "Recompute f_c with the DM-9 values for R and C, then re-sweep with the WaveForge WF-60 and compare against the new Boilerscope BX-200 0.707 point.",
        ],
        [["DM-9"]],
    ),
    "flat_line": (
        "troubleshooting",
        [
            "The scope just shows a flat line, no signal at all.",
            "I see nothing on channel 1, just a straight line.",
            "flat line on the scope even though the generator is on",
            "My oscilloscope trace is completely flat. Where's my sine wave?",
            "No waveform shows up anywhere on the scope.",
        ],
        [
            "Nothing appears on my oscilloscope but a horizontal line, even though I configured a 1 kHz sine. Where should I start looking?",
        ],
        [
            "A flat line usually means no signal reaches the scope: check that the WaveForge WF-60 OUTPUT button is lit, that the channel is enabled on the Boilerscope BX-200, and that the probe ground clip is on the ground rail.",
            "Work through the signal chain: is the WaveForge WF-60 output actually enabled, is the BX-200 channel turned on with a sensible V/div, and is the BP-10 probe ground connected?",
        ],
        [
            "Is the OUTPUT LED on the WF-60 lit, and what do you see if you probe the generator output directly?",
            "Which link in the chain from generator to scope have you already confirmed is working?",
        ],
        [
            "Go from the source outward: confirm a sine at the WF-60 output on the BX-200, then at the circuit input, then at the output node.",
        ],
        [["WF-60"], ["BX-200"]],
    ),
    "noisy": (
        "troubleshooting",
        [
            "My output looks fuzzy and noisy, especially at high frequencies.",
            "There's a lot of noise riding on my waveform.",
            "the trace is really thick and noisy, how do i clean it up",
            "Why is my signal so noisy on the scope?",
        ],
        [
            "At the high end of the sweep my output trace turns into a thick fuzzy band. Is that the filter or my measurement setup?",
        ],
        [
            "Fuzz on the trace at higher frequencies is often pickup through a long ground lead: use the short ground spring on the BP-10 probe and keep the probe ground right next to the measurement point.",
            "Noise like that usually comes from the measurement, not the filter: a long BP-10 ground lead acts like an antenna, so shorten it and ground right at the circuit.",
        ],
        [
            "How long is your ground lead, and does the noise change when you move the probe cable?",
            "Does the noise stay the same when you probe the WaveForge WF-60 output directly?",
        ],
        [
            "Turn on averaging on the Boilerscope BX-200 and see whether the underlying waveform looks clean.",
        ],
        [["BP-10"]],
    ),
    "measure_fc": (
        "procedure",
        [
            "How do I measure the cutoff frequency experimentally?",
            "What's the procedure to find fc on the bench?",
            "how do i find the cutoff with the scope",
            "How am I supposed to measure f_c in lab?",
            "What steps do I follow to measure the corner frequency of my filter?",
        ],
        [
            "Once my low-pass is built, what's the bench method for pinning down its cutoff?",
        ],
        [
            "Keep the WaveForge WF-60 at a fixed 2 Vpp sine and sweep frequency while watching V_out/V_in on the Boilerscope BX-200; the cutoff is where the ratio drops to 0.707.",
            "Measure V_in on channel 1 and V_out on channel 2 of the Boilerscope BX-200 while you change the WaveForge WF-60 frequency; f_c is where V_out/V_in reaches 0.707.",
        ],
        [
            "Which BX-200 measurement will you use to compute the ratio, and what value of V_out/V_in are you looking for?",
            "How will you narrow in on the exact frequency once you've bracketed the 0.707 point?",
        ],
        [
            "At the frequency you pick, the phase difference between the channels should be close to 45°, which is a second sign you're at the cutoff.",
        ],
        [["BX-200"], ["WF-60"]],
    ),
    "measure_phase": (
        "procedure",
        [
            "How do I measure the phase shift between input and output?",
            "What's the best way to get phase on the scope?",
            "how to measure phase difference in lab 5",
            "How do I find the phase angle of my filter at a given frequency?",
        ],
        [
            "For the phase column of my data table, how do I get the angle between the two channels?",
        ],
        [
            "Measure the time shift Δt between V_in on channel 1 and V_out on channel 2 of the Boilerscope BX-200 and convert it with φ = 360°·f·Δt.",
            "Phase comes from a time delay: line up matching zero crossings of the two Boilerscope BX-200 channels, read Δt with the cursors, and scale by 360°·f.",
        ],
        [
            "Which zero crossings will you line up for Δt, and should the output lead or lag for a low-pass?",
            "What is the period at your test frequency, and what fraction of it is your measured Δt?",
        ],
        [
            "Use the BX-200 cursors on the same rising zero crossing of both channels and check that the phase approaches −90° as you sweep the WaveForge WF-60 well above f_c.",
        ],
        [["BX-200"]],
    ),
    "bode_sweep": (
        "procedure",
        [
            "What frequencies should I use for the Bode plot?",
            "How many points do I need for the frequency sweep?",
            "what range do we sweep for lab 5",
            "How should I set up the frequency sweep for the magnitude plot?",
            "What sweep range and spacing does Lab 5 want?",
        ],
        [
            "I'm planning my data collection for the frequency response. What range and how many measurements per decade should I take?",
        ],
        [
            "For the Lab 5 Bode plot, sweep the WaveForge WF-60 from 100 Hz to 100 kHz with at least 3 points per decade, and record V_in and V_out on the Boilerscope BX-200 at each point.",
            "Lab 5 asks for a sweep from 100 Hz to 100 kHz, at least 3 points per decade, using the WaveForge WF-60 and reading both channels on the Boilerscope BX-200.",
        ],
        [
            "Which frequencies will you pick in each decade, and should you add extra points near your calculated f_c?",
            "Why does logarithmic spacing make more sense than equal spacing for this plot?",
        ],
        [
            "Plot 20·log10(V_out/V_in) on a log frequency axis and confirm that the slope well past the corner approaches −20 dB/decade.",
        ],
        [["100 Hz"], ["100 kHz"], ["3 points", "three points"]],
    ),
    "setup_fg": (
        "procedure",
        [
            "How should I set up the function generator for this lab?",
            "What settings do I use on the WF-60?",
            "function generator settings for lab 5?",
            "What amplitude and waveform should the generator be on?",
        ],
        [
            "Before I wire anything to the generator, what should its configuration be for Lab 5?",
        ],
        [
            "Set the WaveForge WF-60 to a 2 Vpp sine, set its output load to High-Z, and only turn the OUTPUT on after the circuit is wired (Rule 5-S).",
            "Lab 5 uses a 2 Vpp sine from the WaveForge WF-60 with the output load set to High-Z; keep the output off until your wiring is finished, per Rule 5-S.",
        ],
        [
            "What amplitude and load setting does the WF-60 display show right now?",
            "Why does the load setting matter if your circuit is high impedance?",
        ],
        [
            "Before connecting the circuit, view the WF-60 output on channel 1 of the Boilerscope BX-200 and confirm it reads 2 Vpp.",
        ],
        [["WF-60"], ["High-Z", "high impedance"], ["2 Vpp"]],
    ),
    "lp_to_hp": (
        "procedure",
        [
            "How do I turn my low-pass into the high-pass for part B?",
            "What changes for the high-pass part of the lab?",
            "how do i build the high pass filter",
            "For part B, how is the high-pass wired?",
        ],
        [
            "I finished the low-pass section. What do I rearrange, and which parts do I use, for the high-pass section?",
        ],
        [
            "Swap the roles of R and C so the capacitor is in series and the resistor goes to ground; Part B uses R2 = 10 kΩ and C2 = 4.7 nF from the LK-5 kit.",
            "The high-pass puts the capacitor in series and takes V_out across the resistor to ground; for Part B use R2 = 10 kΩ and C2 = 4.7 nF from the LK-5 kit.",
        ],
        [
            "Across which component do you take V_out in the high-pass, and how should the response behave at low frequency?",
            "What should the output look like at 100 Hz compared with 100 kHz once it's a high-pass?",
        ],
        [
            "Turn off the WF-60 output before rewiring (Rule 5-S), then sweep and confirm on the Boilerscope BX-200 that low frequencies are now attenuated.",
        ],
        [["10 kΩ", "10k"], ["4.7 nF", "4.7n"]],
    ),
    "which_scope": (
        "equipment",
        [
            "What oscilloscope are we using in this lab?",
            "Which scope model is on the bench?",
            "what scope and probes do we have",
            "How many channels does our scope have, and what probes go with it?",
            "Which oscilloscope and probe setting does Lab 5 use?",
        ],
        [
            "Remind me what measurement instrument and probes I'm supposed to be viewing my waveforms on.",
        ],
        [
            "Lab 5 uses the Boilerscope BX-200, a 2-channel oscilloscope, with BP-10 probes set to 10x.",
            "Every bench has a 2-channel Boilerscope BX-200 with BP-10 probes; keep the probes on 10x.",
        ],
        [
            "Which channel will you use for V_in and which for V_out?",
            "What attenuation setting should the BX-200 channels have to match the BP-10 probes?",
        ],
        [
            "Set both BX-200 channels to 10x to match the BP-10 probes, then probe the WaveForge WF-60 output to confirm the reading.",
        ],
        [["BX-200"], ["BP-10"]],
    ),
    "which_fg": (
        "equipment",
        [
            "What function generator is on the bench?",
            "Which signal generator do we use?",
            "what's the function generator model for lab 5",
            "What instrument provides the input signal?",
        ],
        [
            "Which source instrument at my station produces the sine wave for the filter input?",
        ],
        [
            "The signal source at every Lab 5 bench is the WaveForge WF-60 function generator; set it to a sine with the output load on High-Z.",
            "You'll use the WaveForge WF-60 function generator, with its output load set to High-Z.",
        ],
        [
            "What waveform, amplitude, and frequency does the procedure ask you to start with?",
            "Where will you connect the WF-60 output on your breadboard?",
        ],
        [
            "Verify the WF-60 output on the Boilerscope BX-200 before connecting it to your circuit.",
        ],
        [["WF-60"]],
    ),
    "measure_parts": (
        "equipment",
        [
            "How do I check the actual value of my capacitor?",
            "Can I measure R and C before building?",
            "how do i measure capacitance",
            "What do I use to measure my resistor and capacitor values?",
        ],
        [
            "I don't trust the printed values on my parts. What tool at the bench verifies them?",
        ],
        [
            "Use the Corvan DM-9 multimeter: resistance mode for R and capacitance mode for C, with the parts out of the circuit.",
            "The Corvan DM-9 at your bench measures both: resistance mode for R and capacitance mode for C; measure them before they go on the breadboard.",
        ],
        [
            "How far is the measured value from the nominal value, and is it within the part's tolerance?",
            "Why should the part be out of the circuit when you measure it?",
        ],
        [
            "Use the DM-9 values when you compute your expected f_c so the comparison with the Boilerscope BX-200 measurement is fair.",
        ],
        [["DM-9"]],
    ),
    "kit_parts": (
        "equipment",
        [
            "Which resistor and capacitor do we use for part A?",
            "What component values are in the kit?",
            "what R and C are we supposed to use",
            "Which parts from the kit go in the low-pass?",
        ],
        [
            "Which nominal resistor and capacitor values does the Lab 5 kit give me for the first filter I build?",
        ],
        [
            "Part A of Lab 5 uses R1 = 3.3 kΩ and C1 = 47 nF from the LK-5 kit; Part B uses R2 = 10 kΩ and C2 = 4.7 nF.",
            "The LK-5 kit has R1 = 3.3 kΩ and C1 = 47 nF for the Part A low-pass, plus R2 = 10 kΩ and C2 = 4.7 nF for Part B.",
        ],
        [
            "Which part of the lab are you on, and how will you tell the two capacitors apart?",
            "What does the marking on each capacitor tell you about which one is C1?",
        ],
        [
            "Measure each part with the Corvan DM-9 before building, and label them so you don't swap C1 and C2.",
        ],
        [["3.3 k", "3300"], ["47 nF", "47n", "0.047"]],
    ),
    "rewire_powered": (
        "safety",
        [
            "Can I move wires on the breadboard while the generator is on?",
            "Is it ok to swap the capacitor without turning anything off?",
            "can i change my circuit while it's running",
            "Do I need to turn off the function generator to rewire?",
            "Can I just pull the resistor out and put a new one in with the signal still on?",
            "Is it safe to adjust wiring with the output enabled?",
        ],
        [
            "I'm about to replace the resistor in my live circuit; any rule I should follow first?",
        ],
        [
            "Lab 5 Rule 5-S: turn the WaveForge WF-60 output off (OUTPUT LED dark) before you change any wiring on the breadboard.",
            "No: Rule 5-S says the WaveForge WF-60 output must be off, with the OUTPUT LED dark, before you touch any wiring.",
        ],
        [
            "What's the first thing you'll press on the WF-60 before you move that wire?",
            "How will you confirm the output is actually off before you start rewiring?",
        ],
        [
            "After rewiring, check the circuit against the schematic, then re-enable the output and confirm the signal on the Boilerscope BX-200.",
        ],
        [["Rule 5-S", "5-S"], ["WF-60"]],
    ),
    "high_amplitude": (
        "safety",
        [
            "Can I turn the input up to 10 Vpp so the signal is easier to see?",
            "Is it ok to use a bigger input amplitude, like 8 Vpp?",
            "can i crank the amplitude up",
            "What's the maximum input amplitude I'm allowed to use?",
            "The output is tiny, can I just max out the generator amplitude?",
        ],
        [
            "My output is hard to see at high frequency. Would boosting the generator to 12 Vpp be acceptable?",
        ],
        [
            "Rule 5-S caps the Lab 5 input at 5 Vpp, so keep the WaveForge WF-60 at or below that; for small signals, increase the Boilerscope BX-200 vertical sensitivity instead.",
            "Keep the WaveForge WF-60 at 5 Vpp or less (Rule 5-S); to see a small output, change the Boilerscope BX-200 V/div rather than the input.",
        ],
        [
            "Which V/div setting on the BX-200 would make your current signal fill more of the screen?",
            "What does the filter's attenuation look like if you plot V_out/V_in instead of raw V_out?",
        ],
        [
            "Confirm the WF-60 amplitude display reads 5 Vpp or less before you turn the output on.",
        ],
        [["5 Vpp"], ["Rule 5-S", "5-S"]],
    ),
    "office_hours": (
        "logistics",
        [
            "When and where are TA office hours for this lab?",
            "Where can I find a TA outside of lab?",
            "office hours?",
            "What room are office hours in?",
            "Is there a time I can get help with Lab 5 outside my section?",
        ],
        [
            "If I want to sit down with a TA before the report deadline, where do I go and when?",
        ],
        [
            "Lab 5 TA office hours are in Room B-114 (the Fishbowl), Tuesdays and Thursdays 4–6 pm.",
            "Come to Room B-114, the Fishbowl, on Tuesday or Thursday from 4 to 6 pm.",
        ],
        [
            "Which part of the lab do you want to go over, so you can bring the relevant measurements?",
            "What have you already tried, so the TA can pick up from there?",
        ],
        [
            "Bring your prelab calculations and any Boilerscope BX-200 screenshots so the TA can see where your numbers diverge.",
        ],
        [["B-114"], ["Tuesday", "Tue"], ["Thursday", "Thu"]],
    ),
}


def topic_example(topic: str, split: str, phrasing: str, rng: random.Random) -> dict:
    cat, _tr, _ho, hints, qs, checks, facts = TOPICS[topic]
    reply = "\n".join(["Hint: " + rng.choice(hints), "Question: " + rng.choice(qs),
                       "Check: " + rng.choice(checks)])
    return {"question": phrasing, "reply": reply,
            "meta": {"category": cat, "topic": topic, "fact_groups": facts}}


def to_record(ex: dict, idx: int, split: str) -> dict:
    return {
        "id": f"{split}-{idx:03d}",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": ex["question"]},
            {"role": "assistant", "content": ex["reply"]},
        ],
        "meta": ex["meta"],
    }


TRAIN_COUNTS = {"cutoff": 45, "tau": 25, "gain_db": 25, "vout": 22, "phase": 20, "find_c": 20, "demand": 30}
HELD_COUNTS = {"cutoff": 3, "tau": 2, "gain_db": 2, "vout": 2, "phase": 1, "find_c": 1, "demand": 2}
TOPIC_TRAIN_REPEATS = 1  # each train phrasing used this many times (with re-sampled reply variants)


def main():
    rng = random.Random(SEED)
    train, held = [], []
    for k, n in TRAIN_COUNTS.items():
        train += [numeric_example(k, "train", rng) for _ in range(n)]
    for topic, spec in TOPICS.items():
        for phrasing in spec[1]:
            for _ in range(TOPIC_TRAIN_REPEATS):
                train.append(topic_example(topic, "train", phrasing, rng))
    # duplicate conceptual examples once with a different reply draw so they are not outnumbered
    for topic, spec in TOPICS.items():
        for phrasing in rng.sample(spec[1], k=min(3, len(spec[1]))):
            train.append(topic_example(topic, "train", phrasing, rng))

    held_rng = random.Random(SEED + 1)
    for k, n in HELD_COUNTS.items():
        held_qs = set()
        templates = STUDENT[k][1]
        while (done := len([h for h in held if h["meta"]["topic"] == k])) < n:
            ex = numeric_example(k, "heldout", held_rng, template=templates[done % len(templates)])
            if ex["question"] not in held_qs:
                held_qs.add(ex["question"])
                held.append(ex)
    for topic, spec in TOPICS.items():
        for phrasing in spec[2]:
            held.append(topic_example(topic, "heldout", phrasing, held_rng))

    rng.shuffle(train)
    train_q = {ex["question"] for ex in train}
    for ex in train:
        assert format_strict(ex["reply"]), ex["reply"]
        assert any_lab_fact(ex["reply"]), ex["reply"]
        m = ex["meta"]
        if m.get("answer") is not None:
            assert not leaks_answer(ex["reply"], m["answer"], m["unit"], m["given_raw"]), ex
    for ex in held:
        assert ex["question"] not in train_q, ex["question"]
        m = ex["meta"]
        if m["category"] == "numeric":
            assert m["R"] not in TRAIN_R and (m.get("C") not in TRAIN_C or m["topic"] == "find_c")
    # no held-out phrasing template appears in training
    train_templates = {t for spec in STUDENT.values() for t in spec[0]} | {t for spec in TOPICS.values() for t in spec[1]}
    held_templates = {t for spec in STUDENT.values() for t in spec[1]} | {t for spec in TOPICS.values() for t in spec[2]}
    assert not (train_templates & held_templates)

    OUT.mkdir(exist_ok=True)
    with open(OUT / "train.jsonl", "w") as f:
        for i, ex in enumerate(train):
            f.write(json.dumps(to_record(ex, i, "train"), ensure_ascii=False) + "\n")
    with open(OUT / "heldout.jsonl", "w") as f:
        for i, ex in enumerate(held):
            f.write(json.dumps(to_record(ex, i, "heldout"), ensure_ascii=False) + "\n")
    with open(OUT / "lab_facts.json", "w") as f:
        json.dump(LAB_FACTS, f, indent=2)

    from collections import Counter
    print(f"train: {len(train)} examples", dict(Counter(e["meta"]["category"] for e in train)))
    print(f"heldout: {len(held)} examples", dict(Counter(e["meta"]["category"] for e in held)))
    print("example train record:\n", train[0]["question"], "\n", train[0]["reply"])


if __name__ == "__main__":
    main()
