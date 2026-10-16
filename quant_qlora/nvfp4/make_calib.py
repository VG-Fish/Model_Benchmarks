#!/usr/bin/env python3
"""Build the NVFP4 calibration set for one model: ~512 course-style chats, rendered with the model's
own chat template, half of them with thinking traces. Runs in the serving venv against a running
vLLM server of the bf16 model (pipeline.sbatch starts one).

    python make_calib.py --base-url http://127.0.0.1:PORT/v1 --served-model ornith9b-bf16-base \
        --tokenizer <bf16 HF dir or id> --out-dir /scratch/rowdy/gopal21/gb10_sweep/calib/ornith9b

Stages (each is skipped when its output already exists, so a rerun resumes):
 1. corpus  (shared by all models, <calib root>/corpus.json): for each of the 48 lab topics below
    the served model writes a lab-handout section and ten student questions about it. There is no
    real lab-manual corpus in the repo, and loadgen's eight excerpts are too few for 512 distinct
    prompts. The first model to run writes the corpus; later models reuse it, so every model and
    every later checkpoint (QLoRA merges) calibrates on the same prompts.
 2. prompts (512, seeded): 70% RAG-style (co_TA system prompt + 1-3 handout sections, the right one
    plus distractors + a student question), 15% loadgen-style (loadgen.make_prompt with its
    hand-written excerpts, 0.5k-2k tokens), 15% bare questions. Even-numbered prompts think.
 3. responses from the bf16 model itself (gen.jsonl): thinking prompts at temperature 0.6 with
    max 1536 tokens (a cut-off trace is still in-distribution text), others at 0.7 with max 768.
 4. render (calib.jsonl): chat_template(messages, add_generation_prompt, enable_thinking) + the
    generated completion, i.e. exactly the token stream the server sees while answering.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "loadgen"))
from loadgen import EXCERPTS, QUESTIONS, make_prompt  # noqa: E402

# (course, topic) pairs. Course numbers follow Purdue ECE lab courses; contents are generic.
TOPICS = [
    ("ECE 20700", "Digital multimeter: measuring DC voltage, current and resistance, and meter loading"),
    ("ECE 20700", "Bench power supply: constant-voltage and constant-current modes, setting the current limit"),
    ("ECE 20001", "Breadboard layout, split power rails and good wiring practice"),
    ("ECE 20001", "Resistor color codes, tolerance, and measuring series and parallel combinations"),
    ("ECE 20001", "Voltage divider design and the loading effect of a connected load"),
    ("ECE 20001", "Verifying KVL and KCL in a two-loop resistive circuit"),
    ("ECE 20001", "Measuring Thevenin and Norton equivalents (open-circuit voltage, short-circuit current)"),
    ("ECE 20001", "Maximum power transfer with a potentiometer load"),
    ("ECE 20700", "Oscilloscope basics: triggering, timebase, vertical scale, and 10x probe compensation"),
    ("ECE 20700", "Function generator: 50-ohm vs High-Z output setting, DC offset and duty cycle"),
    ("ECE 20700", "RC circuit step response and measuring the time constant with a square wave"),
    ("ECE 20002", "RL circuit transients and inductive kickback"),
    ("ECE 20700", "RC low-pass and high-pass filters: frequency response and Bode plots"),
    ("ECE 20002", "Series RLC resonance, quality factor and bandwidth"),
    ("ECE 20002", "Measuring AC phase shift with time delay and Lissajous figures"),
    ("ECE 20800", "Diode I-V characteristic and forward voltage measurement"),
    ("ECE 20800", "Half-wave and full-wave rectifiers with a capacitor filter, and ripple voltage"),
    ("ECE 20800", "Zener diode shunt voltage regulator"),
    ("ECE 20001", "LED current-limiting resistor selection and PWM dimming"),
    ("ECE 20800", "BJT as a switch: choosing the base resistor and checking saturation"),
    ("ECE 20800", "BJT common-emitter amplifier: biasing, small-signal gain and clipping"),
    ("ECE 20800", "MOSFET low-side switch driving a relay or motor with a flyback diode"),
    ("ECE 20002", "Op-amp inverting and non-inverting amplifiers"),
    ("ECE 20002", "Op-amp integrator, differentiator and summing amplifier"),
    ("ECE 20800", "Op-amp comparator and Schmitt trigger hysteresis"),
    ("ECE 20800", "Second-order Sallen-Key active low-pass filter design"),
    ("ECE 20800", "555 timer in astable and monostable modes"),
    ("ECE 20800", "Wheatstone bridge and instrumentation amplifier for a strain gauge"),
    ("ECE 27000", "74HC-series logic gates: truth tables, unused inputs and fan-out"),
    ("ECE 27000", "Karnaugh map minimization and gate-level implementation"),
    ("ECE 27000", "Combinational design: BCD to 7-segment decoder"),
    ("ECE 27000", "D flip-flops, setup and hold time, and push-button debouncing"),
    ("ECE 27000", "Synchronous counters and clock dividers in Verilog"),
    ("ECE 27000", "Finite state machine design in Verilog: a traffic-light controller"),
    ("ECE 27000", "Verilog testbenches and simulation; blocking vs non-blocking assignments"),
    ("ECE 27000", "FPGA flow: synthesis, pin constraints and reading the timing report"),
    ("ECE 36200", "Microcontroller GPIO: input pull-ups and reading switches"),
    ("ECE 36200", "Timers and interrupts: writing an ISR and using volatile variables"),
    ("ECE 36200", "ADC: reference voltage, resolution, and converting counts to volts"),
    ("ECE 36200", "PWM generation for servo and DC motor speed control"),
    ("ECE 36200", "UART serial communication: baud rate, framing and debugging garbage characters"),
    ("ECE 36200", "I2C sensor interfacing: addresses, pull-up resistors and ACK/NACK"),
    ("ECE 36200", "SPI interfacing with a shift register driving LEDs"),
    ("ECE 20001", "DC motor control with an L293D H-bridge, separate motor supply and common ground"),
    ("ECE 20001", "Thermistor and photoresistor sensors in a voltage divider, and calibration"),
    ("ECE 20700", "Sampling and aliasing: Nyquist rate and using the oscilloscope FFT"),
    ("ECE 20001", "Lab safety: charged capacitors, current limits, ESD, soldering and DMM fuses"),
    ("ECE 20700", "Lab report error analysis: percent error, significant figures and uncertainty"),
]

SYSTEM_PROMPTS = [
    ("You are co_TA, a teaching assistant for undergraduate electrical and computer engineering "
     "(ECE) labs. Help students understand concepts, debug circuits and code, and prepare for lab. "
     "Guide rather than hand over answers. Use the lab manual context when it is relevant."),
    ("You are a lab TA for a Purdue ECE course. Answer using the lab manual excerpts provided. "
     "Point students to the relevant step or principle, ask what they measured, and never give "
     "away graded answers. Keep lab safety first."),
    ("You are co_TA. Students ask you questions while they work on their lab. Be concise, check "
     "their calculations when they show work, and give hints instead of final answers to graded "
     "questions."),
]

SECTION_PROMPT = (
    "Write the {course} lab manual section for this lab: {topic}.\n"
    "Format it like a real university lab handout: a title, objectives, a list of equipment and "
    "components with specific part numbers and values, a short background with the key equations, "
    "a numbered procedure of 8-14 steps with specific instrument settings and the values students "
    "must record, a plain-text data table, and safety and troubleshooting notes. 450-700 words. "
    "Plain text only, no preamble."
)
QUESTIONS_PROMPT = (
    "Here is a lab handout:\n\n{section}\n\n"
    "Write 10 different messages that undergraduate students would really send to a "
    "teaching-assistant chatbot while doing this lab. Mix: conceptual 'why' questions; messages "
    "that show the student's own calculation or measurement with specific numbers (some of them "
    "wrong) and ask whether it is right; debugging messages describing a symptom on the bench; "
    "messages that paste a short code snippet (C, Arduino or Verilog) when the lab involves code; "
    "procedural 'what do I set X to' questions; and one that asks for the final answer outright. "
    "Write in a student's voice, 1-4 sentences each (a code snippet may be longer). Output exactly "
    "10 lines, numbered '1.' to '10.', nothing else."
)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def reasoning_of(msg: dict) -> str:
    return msg.get("reasoning_content") or msg.get("reasoning") or ""


async def chat_many(base_url: str, model: str, reqs: list[dict], conc: int, label: str) -> list[dict]:
    """POST every request body (non-streaming) with `conc` in flight; returns the message dicts."""
    url = base_url.rstrip("/") + "/chat/completions"
    sem = asyncio.Semaphore(conc)
    out: list[dict | None] = [None] * len(reqs)
    done = 0
    t0 = time.time()
    async with httpx.AsyncClient(timeout=httpx.Timeout(1800.0),
                                 limits=httpx.Limits(max_connections=conc + 4)) as cl:
        async def one(i: int, body: dict):
            nonlocal done
            async with sem:
                for attempt in range(3):
                    try:
                        r = await cl.post(url, json={"model": model, **body})
                        r.raise_for_status()
                        j = r.json()
                        ch = j["choices"][0]
                        out[i] = {"content": ch["message"].get("content") or "",
                                  "reasoning": reasoning_of(ch["message"]),
                                  "finish_reason": ch.get("finish_reason"),
                                  "usage": j.get("usage") or {}}
                        break
                    except Exception as e:  # noqa: BLE001
                        if attempt == 2:
                            out[i] = {"content": "", "reasoning": "", "finish_reason": "error",
                                      "error": repr(e)[:500], "usage": {}}
                        else:
                            await asyncio.sleep(5)
                done += 1
                if done % 32 == 0 or done == len(reqs):
                    toks = sum((x or {}).get("usage", {}).get("completion_tokens", 0) for x in out)
                    log(f"[{label}] {done}/{len(reqs)} done, {toks} completion tokens, "
                        f"{toks / max(1e-9, time.time() - t0):.0f} tok/s")
        await asyncio.gather(*(one(i, b) for i, b in enumerate(reqs)))
    return out  # type: ignore[return-value]


def parse_questions(text: str) -> list[str]:
    qs = []
    cur = None
    for line in text.splitlines():
        s = line.strip()
        head = s.split(".", 1)
        if len(head) == 2 and head[0].isdigit() and 1 <= int(head[0]) <= 20:
            if cur:
                qs.append(cur.strip())
            cur = head[1].strip()
        elif cur is not None and s:
            cur += "\n" + line.rstrip()
    if cur:
        qs.append(cur.strip())
    return [q.strip('"') for q in qs if len(q) > 15]


def build_corpus(args) -> dict:
    path = Path(args.corpus)
    if path.exists():
        corpus = json.loads(path.read_text())
        log(f"corpus: reusing {path} ({len(corpus['sections'])} sections, "
            f"{sum(len(s['questions']) for s in corpus['sections'])} questions, by {corpus['generator']})")
        return corpus
    off = {"chat_template_kwargs": {"enable_thinking": False}}
    gen = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "seed": args.seed}
    reqs = [{"messages": [{"role": "user", "content": SECTION_PROMPT.format(course=c, topic=t)}],
             "max_tokens": 1400, **gen, **off} for c, t in TOPICS]
    secs = asyncio.run(chat_many(args.base_url, args.served_model, reqs, args.conc, "corpus-sections"))
    reqs = [{"messages": [{"role": "user", "content": QUESTIONS_PROMPT.format(section=s["content"])}],
             "max_tokens": 1400, **gen, **off} for s in secs]
    qres = asyncio.run(chat_many(args.base_url, args.served_model, reqs, args.conc, "corpus-questions"))
    sections = []
    for (course, topic), s, q in zip(TOPICS, secs, qres):
        qs = parse_questions(q["content"])
        if not s["content"].strip() or len(qs) < 3:
            log(f"corpus: dropped topic '{topic}' (section {len(s['content'])} chars, {len(qs)} questions)")
            continue
        sections.append({"course": course, "topic": topic, "text": s["content"].strip(), "questions": qs})
    corpus = {"generator": args.served_model, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "seed": args.seed, "sections": sections}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(corpus, indent=1, ensure_ascii=False))
    log(f"corpus: wrote {path} ({len(sections)} sections)")
    return corpus


def build_prompts(corpus: dict, n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    secs = corpus["sections"]
    all_q = [(i, q) for i, s in enumerate(secs) for q in s["questions"]]
    rng.shuffle(all_q)
    prompts = []
    for k in range(n):
        ti, q = all_q[k % len(all_q)]
        u = rng.random()
        if u < 0.70:
            kind = "rag"
            others = rng.sample([j for j in range(len(secs)) if j != ti], rng.choice([0, 1, 2]))
            ctx_ids = others + [ti]
            rng.shuffle(ctx_ids)
            ctx = "\n\n".join(f"[{m + 1}] {secs[j]['course']} lab manual excerpt:\n{secs[j]['text']}"
                              for m, j in enumerate(ctx_ids))
            msgs = [{"role": "system", "content": rng.choice(SYSTEM_PROMPTS)},
                    {"role": "user", "content": f"Lab manual context:\n\n{ctx}\n\nStudent question: {q}"}]
        elif u < 0.85:
            kind = "loadgen"
            random.seed(seed * 100003 + k)  # loadgen.make_prompt uses the global RNG
            qq = rng.choice(QUESTIONS) if rng.random() < 0.5 else q
            msgs = [{"role": "user", "content": make_prompt(rng.choice([2000, 4000, 8000]), qq)}]
        else:
            kind = "bare"
            msgs = [{"role": "system", "content": rng.choice(SYSTEM_PROMPTS)},
                    {"role": "user", "content": q}]
        prompts.append({"id": f"c{k:04d}", "kind": kind, "topic": secs[ti]["topic"],
                        "thinking": k % 2 == 0, "messages": msgs})
    return prompts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--served-model", required=True)
    ap.add_argument("--tokenizer", required=True, help="bf16 HF dir or id (for its chat template)")
    ap.add_argument("--out-dir", required=True, help="<calib root>/<model>")
    ap.add_argument("--corpus", default=None, help="default: <out-dir>/../corpus.json")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--conc", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--think-max-tokens", type=int, default=1536)
    ap.add_argument("--answer-max-tokens", type=int, default=768)
    ap.add_argument("--think-kwargs-cycle", default="[{}]",
                    help='JSON list of extra chat_template_kwargs cycled over thinking prompts, e.g. '
                         '\'[{"reasoning_effort":"low"},{"reasoning_effort":"medium"},{}]\'')
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    args.corpus = args.corpus or str(out.parent / "corpus.json")
    cycle = json.loads(args.think_kwargs_cycle)

    corpus = build_corpus(args)
    prompts = build_prompts(corpus, args.n, args.seed)
    t_think = 0
    for p in prompts:
        if p["thinking"]:
            p["template_kwargs"] = {"enable_thinking": True, **cycle[t_think % len(cycle)]}
            t_think += 1
        else:
            p["template_kwargs"] = {"enable_thinking": False}

    gen_path = out / "gen.jsonl"
    if gen_path.exists() and sum(1 for _ in gen_path.open()) == len(prompts):
        log(f"gen: reusing {gen_path}")
        gens = [json.loads(l) for l in gen_path.open()]
    else:
        reqs = []
        for p in prompts:
            if p["thinking"]:
                samp = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_tokens": args.think_max_tokens}
            else:
                samp = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_tokens": args.answer_max_tokens}
            reqs.append({"messages": p["messages"], "chat_template_kwargs": p["template_kwargs"],
                         "seed": args.seed + int(p["id"][1:]), **samp})
        t0 = time.time()
        res = asyncio.run(chat_many(args.base_url, args.served_model, reqs, args.conc, "gen"))
        log(f"gen: {len(res)} responses in {time.time() - t0:.0f} s")
        gens = [{**p, **r} for p, r in zip(prompts, res)]
        with gen_path.open("w") as f:
            for g in gens:
                f.write(json.dumps(g, ensure_ascii=False) + "\n")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    eos = "<|im_end|>\n"
    rows, n_bad = [], 0
    for g in gens:
        if g.get("finish_reason") == "error" or not (g["content"] or g["reasoning"]):
            n_bad += 1
            continue
        prompt = tok.apply_chat_template(g["messages"], tokenize=False, add_generation_prompt=True,
                                         **g["template_kwargs"])
        if g["thinking"]:
            comp = g["reasoning"].strip()
            if g["content"]:
                comp += "\n</think>\n\n" + g["content"].strip() + eos
        else:
            comp = g["content"].strip() + eos
        n_p = len(tok(prompt, add_special_tokens=False).input_ids)
        n_c = len(tok(comp, add_special_tokens=False).input_ids)
        rows.append({"id": g["id"], "kind": g["kind"], "topic": g["topic"], "thinking": g["thinking"],
                     "template_kwargs": g["template_kwargs"], "finish_reason": g["finish_reason"],
                     "n_prompt_tokens": n_p, "n_completion_tokens": n_c, "text": prompt + comp})
    with (out / "calib.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    tot = [r["n_prompt_tokens"] + r["n_completion_tokens"] for r in rows]
    th = [r for r in rows if r["thinking"]]
    meta = {
        "model": args.served_model, "tokenizer": args.tokenizer, "corpus": args.corpus,
        "corpus_generator": corpus["generator"], "n": len(rows), "n_failed": n_bad,
        "n_thinking": len(th), "n_thinking_cut_off": sum(r["finish_reason"] == "length" for r in th),
        "n_answer_cut_off": sum(r["finish_reason"] == "length" for r in rows if not r["thinking"]),
        "kinds": {k: sum(r["kind"] == k for r in rows) for k in ("rag", "loadgen", "bare")},
        "tokens_total": sum(tot), "tokens_mean": round(statistics.mean(tot)),
        "tokens_median": statistics.median(tot), "tokens_max": max(tot),
        "think_tokens_mean": round(statistics.mean(r["n_completion_tokens"] for r in th)) if th else 0,
        "think_kwargs_cycle": cycle, "seed": args.seed,
        "sampling": {"thinking": {"temperature": 0.6, "top_p": 0.95, "max_tokens": args.think_max_tokens},
                     "answer": {"temperature": 0.7, "top_p": 0.8, "max_tokens": args.answer_max_tokens}},
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (out / "calib_meta.json").write_text(json.dumps(meta, indent=1))
    log("calib:", json.dumps(meta))


if __name__ == "__main__":
    main()
