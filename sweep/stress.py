"""Run student workloads against an already running sweep server.

  python -m sweep.stress --server-dir results/servers/KEY.mtp1-JOB \
      --levels off,low,medium,high --questions-per-student 5

Each step warms one outside-eval question per student, then each student completes N
questions sequentially, cycling the same first 50 questions as the MTP agreement check.
The ramp doubles and binary searches with sweep.stress_lib. Records, metrics, step rows,
and the partial summary are flushed as the run progresses. Warm-up is never measured.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

from sweep import reasoning, run_eval, serverstats, stress_lib
from sweep.client import run_request, to_record
from sweep.registry import LEVELS, OPTIONS, config_id, resolve


def fit_context(messages: list[dict], target: int, token_count) -> tuple[list[dict], int]:
    """Pad a text prompt to a tokenized context length, preserving the real question.

    Context experiments measure the full chat-templated prompt (including retrieval).
    A question already longer than the target is rejected; retrieved evidence is never
    truncated. Padding is clearly marked as irrelevant benchmark text.
    """
    original = token_count(messages)
    if original > target:
        raise ValueError(f"original prompt ({original} tokens) exceeds context target {target}")
    if original == target:
        return messages, original
    padded = [dict(m) for m in messages]
    index = next((i for i in range(len(padded) - 1, -1, -1) if padded[i]["role"] == "user"), None)
    if index is None or not isinstance(padded[index]["content"], str):
        raise ValueError("context padding requires a text user question")
    question = padded[index]["content"]

    def candidate(n):
        padded[index]["content"] = ("[Irrelevant benchmark padding; ignore this background.]\n"
                                    + "reference " * n + "\n[Original question]\n" + question)
        return token_count(padded)

    if candidate(0) > target:
        raise ValueError("context target leaves insufficient room for the padding marker")
    low, high = 0, max(1, target - original)
    while candidate(high) <= target:
        high *= 2
    while high - low > 1:
        middle = (low + high) // 2
        if candidate(middle) <= target:
            low = middle
        else:
            high = middle
    return padded, candidate(low)


def step_metrics(samples: list[dict]) -> dict:
    """Peak KV usage and counter deltas over measured work, excluding warm-up."""
    first, last = (samples[0], samples[-1]) if samples else ({}, {})
    before, after = serverstats.compact(first), serverstats.compact(last)
    spec = serverstats.spec_decode(before, after)
    kv = [v for snap in samples for k, v in snap.items()
          if k.split("{", 1)[0] in ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc")]
    preemption_present = all(any(k.split("{", 1)[0] in ("vllm:num_preemptions", "vllm:num_preemptions_total")
                                 for k in snap) for snap in (first, last))
    preemptions = serverstats.counter(last, "vllm:num_preemptions") - serverstats.counter(first, "vllm:num_preemptions")
    reset = any(value < 0 for value in spec["delta"].values())
    error = None
    if not preemption_present or not math.isfinite(preemptions):
        error = "preemption metrics missing or invalid at the start/end of the measured step"
    elif reset:
        error = "server metrics counters reset during the measured step"
    return {"kv_usage_max": max(kv) if kv else None,
            "preemptions": int(preemptions) if preemption_present and math.isfinite(preemptions) and preemptions >= 0 else None,
            "mtp_accept_len": spec["mtp_mean_accept_len"],
            "spec_decode_before": before, "spec_decode_after": after,
            "spec_decode_delta": spec["delta"],
            "mtp_mean_accept_len": spec["mtp_mean_accept_len"],
            "mtp_draft_accept_rate": spec["mtp_draft_accept_rate"],
            "mtp_accept_rate_per_pos": spec["mtp_accept_rate_per_pos"],
            "metrics_counter_reset": reset, "metrics_error": error}


class StressRunner(run_eval.Runner):
    """The eval server, reasoning settings, streaming client and tools with a ramp workload."""

    async def request(self, messages, base, max_tokens, extras, sampling, n, tools, session):
        a = self.a
        timeout = a.request_timeout
        if a.deadline_epoch:
            timeout = min(timeout, a.deadline_epoch - time.time())
        started = time.time()

        async def send():
            if tools is None:
                return await run_request(self.client, a.ckpt, messages, base, max_tokens=max_tokens,
                                         extra_body=extras, sampling=sampling, seed=0, n=n)
            kwargs, body = run_eval.tool_call_kwargs(tools.run_with_tools, max_tokens, sampling, 0, extras)
            result = await tools.run_with_tools(self.client, a.ckpt, messages, body, session, **kwargs)
            return to_record(base, result, max_tokens=max_tokens, n_samples=n, t_start_epoch=started)

        try:
            if timeout <= 0:
                raise TimeoutError("job deadline reached")
            return await asyncio.wait_for(send(), timeout)
        except Exception as exc:  # noqa: BLE001 - errors and timeouts are measured ramp failures
            return to_record(base, {"error": f"{type(exc).__name__}: {exc}"[:1000],
                                    "total_s": time.time() - started},
                             max_tokens=max_tokens, n_samples=n, t_start_epoch=started)

    def expired(self):
        return bool(self.a.deadline_epoch and time.time() >= self.a.deadline_epoch)

    def prepare_messages(self, messages, extras):
        def count(msgs):
            tokens = run_eval.prompt_tokens(self.a.base_url, self.a.ckpt, msgs, extras)
            if tokens is None:
                raise ValueError("/tokenize failed; cannot safely allocate the generation context")
            return tokens

        if self.a.context_tokens:
            return fit_context(messages, self.a.context_tokens, count)
        return messages, count(messages)

    async def run_level(self, level: str) -> Path:
        a = self.a
        cap = a.cap or (reasoning.CAP8K if a.option == "cap8k" and level == "high" else reasoning.DEFAULT_CAP)
        budgets = reasoning.load_budgets(a.budgets)
        extras = reasoning.request_extras(self.model, level, budgets, cap)
        description = reasoning.describe(self.model, level, budgets, cap)
        sampling_name, sampling, _, n_samples = self.sampling(a.option)
        cid = config_id(a.ckpt, level, a.k, a.option)
        items = self.items_all[:50]
        if not items:
            raise ValueError("eval file is empty; a stress ramp needs at least one question")
        supplemental = a.arrival == "open" or a.context_tokens is not None
        result_root = run_eval.ROOT / a.results_root
        if supplemental:
            out = result_root / "stress_extra" / cid / (stress_lib.utc_stamp() + f"-{a.arrival}-{a.context_tokens or 'retrieved'}")
        else:
            out = stress_lib.stress_dir(cid, results=result_root)
        out.mkdir(parents=True, exist_ok=False)
        ramp = stress_lib.Ramp(max_students=a.max_students, start=a.start_students)
        rate_steps = []
        max_rate, end_rule = 0.0, None
        meta = dict(config_id=cid, ckpt_key=a.ckpt, level=level, k=a.k, option=a.option,
                    arrival=a.arrival, context_tokens=a.context_tokens, questions_per_student=a.questions_per_student,
                    n_questions=len(items), eval_file=run_eval.rel(a.eval_file), eval_sha256_16=self.eval_sha,
                    sampling=sampling_name, sampling_params=sampling, n_samples=n_samples,
                    max_model_len=self.max_model_len, request_extras=extras,
                    checkpoint_path=self.ck.path, server_dir=run_eval.rel(self.server_dir) if self.server_dir else None,
                    served_flags=self.served_flags, vllm_version=self.vllm_version,
                    start_epoch=time.time(), complete=False)

        def persist():
            if a.arrival == "closed":
                return stress_lib.write_run(out, ramp, a.latency_target, **meta)
            with (out / "rates.csv").open("w", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=("request_rate", *stress_lib.STEPS_COLUMNS))
                writer.writeheader()
                writer.writerows(rate_steps)
            summary = dict(meta, max_request_rate=max_rate, end_rule=end_rule, n_steps=len(rate_steps),
                           latency_target_s=a.latency_target, duration_s=a.duration,
                           request_rates=a.request_rates, warmup_students=a.warmup_students)
            return stress_lib.write_summary(out / "summary.json", summary)

        stress_lib.write_summary(out / "run_meta.json", meta)
        persist()
        print(f"== {cid}: stress N={a.questions_per_student}, {len(items)} questions -> {run_eval.rel(out)}", flush=True)
        if len(items) < 50:
            print(f"[stress] only {len(items)} eval questions available; cycling all of them", file=sys.stderr)

        # /tokenize runs outside the measured interval and uses the same chat-template kwargs.
        prepared = []
        for item in items:
            messages, pt = await asyncio.to_thread(self.prepare_messages, item["messages"], extras)
            room = self.max_model_len - pt - 16
            if room < 16:
                raise ValueError(f"{item['id']}: prompt leaves no generation room in max_model_len={self.max_model_len}")
            completion_tokens = (cap if level != "off" else 0) + a.answer_max
            prepared.append((dict(item, messages=messages), min(completion_tokens, room), pt))

        base = dict(config_id=cid, kind="stress", level=level, **description,
                    temperature=sampling.get("temperature", 0), seed=0,
                    _limit_tokens=reasoning.budget_tokens(self.model, level, budgets, cap))
        complete = False
        try:
            async with run_eval.tool_session(a.option == "tools") as (tools, session):
                while not self.expired():
                    if a.arrival == "closed":
                        students = ramp.next_students()
                        rate = None
                        if students is None:
                            break
                        step_name = f"{len(ramp.steps) + 1:03d}-students{students}"
                    else:
                        if end_rule or len(rate_steps) == len(a.request_rates):
                            break
                        students = a.warmup_students
                        rate = a.request_rates[len(rate_steps)]
                        step_name = f"{len(rate_steps) + 1:03d}-rate{rate:g}"
                    step_dir = out / "steps" / step_name
                    step, measured = await self.run_step(students, prepared, base, extras, sampling,
                                                         n_samples, cap, tools, session, step_dir, rate=rate)
                    if a.arrival == "closed":
                        ramp.record(step)
                    else:
                        if not step.passed:
                            end_rule = step.fail_rule
                        else:
                            max_rate = rate
                            if len(rate_steps) + 1 == len(a.request_rates) and not end_rule:
                                end_rule = "max"
                        rate_steps.append(dict(request_rate=rate, **asdict(step)))
                    persist()
                    print(f"   students={students} passed={step.passed} p90={step.p90_total} "
                          f"tok/s={step.tok_s_total} preemptions={step.preemptions} errors={step.errors}", flush=True)
                    if not measured["complete"]:
                        break
                complete = (ramp.done if a.arrival == "closed" else end_rule is not None) and not self.expired()
        finally:
            meta.update(complete=complete, end_epoch=time.time())
            stress_lib.write_summary(out / "run_meta.json", meta)
            persist()
        return out

    async def run_step(self, students, prepared, base, extras, sampling, n_samples, cap,
                       tools, session, out, *, rate=None):
        a = self.a
        out.mkdir(parents=True, exist_ok=False)
        base = dict(base, concurrency=students)
        wmsgs = run_eval.warmup_messages(Path(a.warmup_file), self.items_all, students)
        if a.context_tokens:
            cache = {}
            padded = []
            for messages in wmsgs:
                key = json.dumps(messages, sort_keys=True)
                if key not in cache:
                    cache[key] = (await asyncio.to_thread(self.prepare_messages, messages, extras))[0]
                padded.append(cache[key])
            wmsgs = padded
        warmup_start = time.time()
        warmup = await asyncio.gather(*(self.request(m, dict(base, question_id=f"warmup{i}"),
                                                    min(a.warmup_max_tokens, cap + a.answer_max),
                                                    extras, sampling, n_samples, tools, session)
                                        for i, m in enumerate(wmsgs)))
        warmup_errors = sum(bool(r["error"]) for r in warmup)
        records, samples = [], []
        stop = asyncio.Event()
        expected = students * a.questions_per_student if rate is None else math.ceil(rate * a.duration)
        step_meta = dict(students=students, n_requests=expected, complete=False,
                         arrival=a.arrival, request_rate=rate, context_tokens=a.context_tokens,
                         warmup={"n": len(wmsgs), "errors": warmup_errors,
                                 "error": next((r["error"] for r in warmup if r["error"]), None),
                                 "s": round(time.time() - warmup_start, 4)})
        stress_lib.write_summary(out / "step_meta.json", step_meta)
        with (out / "metrics.jsonl").open("w") as metrics_file, (out / "records.jsonl").open("w") as record_file:
            async def capture():
                snap = await asyncio.to_thread(serverstats.metrics_snapshot, a.base_url,
                                               min(10.0, max(0.1, a.metrics_interval)))
                samples.append(snap)
                metrics_file.write(json.dumps({"epoch": time.time(), "metrics": snap}) + "\n")
                metrics_file.flush()

            async def monitor():
                while not stop.is_set():
                    try:
                        await asyncio.wait_for(stop.wait(), a.metrics_interval)
                    except TimeoutError:
                        await capture()

            await capture()
            t0 = time.time()
            poller = asyncio.create_task(monitor())

            async def measured_request(student_id, question_index, item_index, scheduled=None):
                item, max_tokens, prompt_count = prepared[item_index % len(prepared)]
                send_start = time.time()
                rec = await self.request(item["messages"], dict(base, question_id=item["id"]),
                                         max_tokens, extras, sampling, n_samples, tools, session)
                finishes = [sample.get("finish_reason") for sample in rec.get("samples") or [rec]]
                if not rec.get("error") and any(finish != "stop" for finish in finishes):
                    rec["error"] = f"non_natural_completion: sample finish reasons {finishes}"
                if scheduled is not None:
                    # Include client-side dispatch lag in open-loop latency. Requests are
                    # independent tasks; there is no semaphore to turn arrivals into closed loop.
                    lag = max(0.0, send_start - scheduled)
                    overhead = max(0.0, time.time() - send_start - (rec.get("total_s") or 0))
                    for key in ("ttft_s", "ttfa_s", "total_s"):
                        if rec.get(key) is not None:
                            rec[key] = round(rec[key] + lag + overhead, 4)
                    rec.update(scheduled_epoch=scheduled, arrival_lag_s=round(lag, 4))
                rec.update(student_id=student_id, student_question=question_index,
                           benchmark_prompt_tokens=prompt_count)
                rec.pop("_limit_tokens", None)
                records.append(rec)
                record_file.write(json.dumps(rec) + "\n")
                record_file.flush()
                if a.verbose or rec["error"]:
                    print(f"   [{len(records)}/{expected}] student={student_id} q={item['id']} "
                          f"total={rec['total_s']} error={rec['error']}", flush=True)

            async def student(student_id):
                for question_index in range(a.questions_per_student):
                    if self.expired():
                        return
                    await measured_request(student_id, question_index, student_id + students * question_index)

            async def arrivals():
                pending = []
                try:
                    for i in range(expected):
                        scheduled = t0 + i / rate
                        wakeup = min(scheduled, a.deadline_epoch) if a.deadline_epoch else scheduled
                        await asyncio.sleep(max(0.0, wakeup - time.time()))
                        if self.expired():
                            break
                        pending.append(asyncio.create_task(measured_request(i, 0, i, scheduled)))
                    window_end = min(t0 + a.duration, a.deadline_epoch) if a.deadline_epoch else t0 + a.duration
                    await asyncio.sleep(max(0.0, window_end - time.time()))
                finally:
                    if pending:
                        await asyncio.gather(*pending)

            try:
                if not warmup_errors:
                    if rate is None:
                        await asyncio.gather(*(student(i) for i in range(students)))
                    else:
                        await arrivals()
            finally:
                t1 = time.time()
                stop.set()
                await poller
                await capture()
        measurements = step_metrics(samples)
        step = stress_lib.evaluate_step(students, records, t1 - t0, measurements, a.latency_target)
        if warmup_errors or len(records) < expected or measurements["metrics_error"]:
            step.passed, step.fail_rule = False, "error"
            step.errors += warmup_errors + int(len(records) < expected and not warmup_errors)
            step.errors += int(bool(measurements["metrics_error"]))
        step_meta.update(**measurements, n_done=len(records), n_errors=step.errors,
                         start_epoch=t0, end_epoch=t1, wall_s=t1 - t0,
                         complete=(len(records) == expected or bool(warmup_errors)) and not self.expired())
        stress_lib.write_summary(out / "step_meta.json", step_meta)
        return step, step_meta


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default=os.environ.get("SWEEP_BASE_URL"))
    ap.add_argument("--server-dir", default=os.environ.get("SWEEP_SERVER_DIR"))
    ap.add_argument("--ckpt")
    ap.add_argument("--k", type=int)
    ap.add_argument("--levels", default=",".join(LEVELS))
    ap.add_argument("--option", choices=OPTIONS)
    ap.add_argument("--arrival", choices=("closed", "open"), default="closed")
    ap.add_argument("--request-rates", default="", help="open-loop increasing fixed rates, requests/s")
    ap.add_argument("--duration", type=float, default=60.0, help="open-loop arrival window per fixed rate, seconds")
    ap.add_argument("--warmup-students", type=int, default=8, help="warm-up concurrency for open-loop steps")
    ap.add_argument("--context-tokens", type=int, choices=(2048, 8192),
                    help="supplemental padded prompt-length ramp; preserves original question and retrieval")
    ap.add_argument("--eval-file", default=str(run_eval.DEFAULT_EVAL))
    ap.add_argument("--warmup-file", default=str(run_eval.DEFAULT_WARMUP))
    ap.add_argument("--questions-per-student", type=int, default=5)
    ap.add_argument("--start-students", type=int, default=1)
    ap.add_argument("--max-students", type=int, default=stress_lib.DEFAULT_MAX_STUDENTS)
    ap.add_argument("--latency-target", type=float, default=stress_lib.DEFAULT_LATENCY_TARGET_S)
    ap.add_argument("--metrics-interval", type=float, default=1.0)
    ap.add_argument("--request-timeout", type=float, default=1800.0)
    ap.add_argument("--cap", type=int, default=0)
    ap.add_argument("--answer-max", type=int, default=2048)
    ap.add_argument("--warmup-max-tokens", type=int, default=1024)
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--budgets", default=str(reasoning.BUDGETS_PATH))
    ap.add_argument("--deadline-epoch", type=float, default=0)
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    info = serverstats.server_info(a.server_dir)
    a.ckpt = a.ckpt or info.get("ckpt_key")
    a.k = a.k if a.k is not None else info.get("k")
    a.base_url = a.base_url or info.get("base_url")
    if not (a.ckpt and a.k is not None and a.base_url):
        ap.error("need --ckpt, --k and --base-url (or --server-dir with server.json)")
    a.levels = [level.strip() for level in a.levels.split(",") if level.strip()]
    if not a.levels or any(level not in LEVELS for level in a.levels):
        ap.error(f"--levels needs a comma list of {','.join(LEVELS)}")
    for name in ("questions_per_student", "start_students", "max_students", "latency_target",
                 "metrics_interval", "request_timeout", "answer_max", "warmup_max_tokens", "duration", "warmup_students"):
        if not math.isfinite(getattr(a, name)) or getattr(a, name) <= 0:
            ap.error(f"--{name.replace('_', '-')} must be positive")
    try:
        a.request_rates = [float(rate) for rate in a.request_rates.split(",") if rate.strip()]
    except ValueError:
        ap.error("--request-rates needs comma-separated positive numbers")
    if a.arrival == "open" and (not a.request_rates or any(not math.isfinite(r) or r <= 0 for r in a.request_rates)
                                or any(b <= x for x, b in zip(a.request_rates, a.request_rates[1:]))):
        ap.error("--arrival open requires strictly increasing positive --request-rates")
    if a.arrival == "closed" and a.request_rates:
        ap.error("--request-rates requires --arrival open")
    if a.cap < 0 or a.start_students > a.max_students:
        ap.error("need --cap >= 0 and --start-students <= --max-students")
    for level in a.levels:
        try:
            config_id(a.ckpt, level, a.k, a.option)
        except ValueError as exc:
            ap.error(str(exc))
    if a.option and resolve(a.ckpt).model != "ornith9b":
        ap.error("serving push options apply only to Ornith-9B")
    if info and (info.get("ckpt_key") != a.ckpt or info.get("k") != a.k):
        ap.error("checkpoint/MTP depth disagree with server.json")
    if a.option == "tools" and info and not info.get("tools"):
        ap.error("--option tools requires a server started with tool-calling flags")
    # Runner.sampling: grid runs are greedy; bo3 alone uses one model-card seed, n=3.
    a.sampling, a.seeds = "greedy", 0
    return a


async def amain(a):
    runner = StressRunner(a)
    failed = False
    try:
        for level in a.levels:
            if runner.expired():
                print("[stress] job deadline reached", file=sys.stderr)
                return 1
            try:
                directory = await runner.run_level(level)
                failed |= not json.loads((directory / "summary.json").read_text())["complete"]
            except (KeyError, ValueError) as exc:
                print(f"[stress] {a.ckpt} {level}: {exc}", file=sys.stderr)
                failed = True
    finally:
        await runner.client.close()
    return int(failed)


def main():
    sys.exit(asyncio.run(amain(parse_args())))


if __name__ == "__main__":
    main()
