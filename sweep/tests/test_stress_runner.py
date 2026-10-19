"""Student driver integration: real streaming HTTP, real artifacts, and bounded workloads."""
import asyncio
import json

import pytest

from sweep import stress

import mock_vllm


@pytest.fixture()
def server():
    srv, state, url = mock_vllm.start()
    yield state, url
    srv.shutdown()
    srv.server_close()


def eval_file(tmp_path, n=55):
    path = tmp_path / "eval.jsonl"
    path.write_text("".join(json.dumps({
        "id": f"q{i}", "messages": [{"role": "system", "content": "Tutor."},
                                    {"role": "user", "content": f"Measured question {i}?"}],
        "grading": {"type": "exact", "answer": "x"},
    }) + "\n" for i in range(n)))
    return path


def run(url, tmp_path, *extra):
    args = stress.parse_args([
        "--base-url", url, "--ckpt", "ornith9b-bf16-base", "--k", "1",
        "--levels", "off", "--results-root", str(tmp_path / "results"),
        "--eval-file", str(eval_file(tmp_path)), "--questions-per-student", "26",
        "--start-students", "2", "--max-students", "2", "--metrics-interval", "0.01",
        *extra,
    ])
    return asyncio.run(stress.amain(args))


def test_each_student_finishes_n_and_cycles_only_first_fifty_questions(server, tmp_path):
    state, url = server
    assert run(url, tmp_path) == 0
    directory = next((tmp_path / "results" / "stress" / "ornith9b-bf16-base.off.mtp1").iterdir())
    records = [json.loads(s) for s in (directory / "steps" / "001-students2" / "records.jsonl").read_text().splitlines()]
    assert len(records) == 52
    assert {r["question_id"] for r in records} == {f"q{i}" for i in range(50)}
    assert [sum(r["student_id"] == i for r in records) for i in (0, 1)] == [26, 26]
    assert all(r["kind"] == "stress" and r["concurrency"] == 2 for r in records)
    assert all(not r["error"] and r["temperature"] == 0 for r in records)
    assert len(state.bodies) == 54  # 52 measured, exactly one warm-up per student
    summary = json.loads((directory / "summary.json").read_text())
    assert summary["complete"] and summary["max_students"] == 2 and summary["end_rule"] == "max"
    step = json.loads((directory / "steps" / "001-students2" / "step_meta.json").read_text())
    assert step["warmup"]["n"] == 2 and step["n_done"] == 52
    assert step["spec_decode_delta"]["spec_decode_num_drafts"] == 520  # excludes warm-up
    assert step["mtp_mean_accept_len"] == 1.8
    assert (directory / "steps.csv").read_text().splitlines()[1].startswith("2,1,")


def test_metrics_use_step_delta_and_peak_including_mid_step_samples():
    before = {"vllm:num_preemptions_total{engine=\"0\"}": 7,
              "vllm:kv_cache_usage_perc{engine=\"0\"}": 0.1,
              "vllm:spec_decode_num_drafts_total": 10,
              "vllm:spec_decode_num_accepted_tokens_total": 5}
    middle = {"vllm:kv_cache_usage_perc{engine=\"0\"}": 0.95}
    after = {"vllm:num_preemptions_total{engine=\"0\"}": 9,
             "vllm:kv_cache_usage_perc{engine=\"0\"}": 0.2,
             "vllm:spec_decode_num_drafts_total": 20,
             "vllm:spec_decode_num_accepted_tokens_total": 13}
    measurements = stress.step_metrics([before, middle, after])
    assert measurements["kv_usage_max"] == 0.95
    assert measurements["preemptions"] == 2
    assert measurements["mtp_accept_len"] == 1.8
    assert stress.step_metrics([{}, {}])["preemptions"] is None


@pytest.mark.parametrize("level,want", [("off", 2048), ("high", 6144)])
def test_ramp_uses_the_same_completion_limit_as_eval(server, tmp_path, level, want):
    state, url = server
    assert run(url, tmp_path, "--levels", level, "--questions-per-student", "1",
               "--max-students", "1", "--start-students", "1") == 0
    assert state.bodies[-1]["max_tokens"] == want


@pytest.mark.parametrize("flag", ["--questions-per-student", "--max-students", "--metrics-interval",
                                   "--request-timeout", "--latency-target"])
def test_cli_rejects_zero_work_and_invalid_time_limits(flag):
    with pytest.raises(SystemExit) as exc:
        stress.parse_args(["--base-url", "http://localhost/v1", "--ckpt", "ornith9b-bf16-base",
                           "--k", "0", flag, "0"])
    assert exc.value.code == 2


@pytest.mark.parametrize(("option", "cap", "n", "temperature"), [
    ("cap8k", 8192, 1, 0.0), ("bo3", 4096, 3, 1.0),
])
def test_request_options_match_eval_sampling_and_reasoning(server, tmp_path, option, cap, n, temperature):
    state, url = server
    assert run(url, tmp_path, "--levels", "high", "--option", option,
               "--questions-per-student", "1", "--max-students", "1", "--start-students", "1") == 0
    assert len(state.bodies) == 2
    assert all(b["thinking_token_budget"] == cap and b["n"] == n
               and b["temperature"] == temperature for b in state.bodies)


def test_context_padding_keeps_original_question_and_fits_tokenized_prompt():
    messages = [{"role": "system", "content": "Tutor."},
                {"role": "user", "content": "Use R = 10 ohms. What is the current at 5 volts?"}]

    def count(msgs):
        return sum(len(m["content"].split()) for m in msgs) + 8

    padded, tokens = stress.fit_context(messages, 80, count)
    assert tokens == 80
    assert padded[0] == messages[0] and padded[1]["content"].endswith(messages[1]["content"])
    assert messages[1]["content"] == "Use R = 10 ohms. What is the current at 5 volts?"
    with pytest.raises(ValueError, match="exceeds"):
        stress.fit_context(messages, 10, count)


def test_context_ramps_do_not_replace_capacity_results(server, tmp_path):
    _, url = server
    assert run(url, tmp_path, "--questions-per-student", "1", "--max-students", "1",
               "--start-students", "1", "--context-tokens", "2048") == 0
    assert not (tmp_path / "results" / "stress").exists()
    directory = next((tmp_path / "results" / "stress_extra" / "ornith9b-bf16-base.off.mtp1").iterdir())
    summary = json.loads((directory / "summary.json").read_text())
    assert summary["context_tokens"] == 2048 and summary["arrival"] == "closed"
    rec = json.loads((directory / "steps" / "001-students1" / "records.jsonl").read_text())
    assert rec["benchmark_prompt_tokens"] <= 2048 and rec["benchmark_prompt_tokens"] >= 2044


def test_open_loop_schedules_arrivals_without_waiting_for_previous_answer(server, tmp_path, monkeypatch):
    _, url = server
    original = stress.StressRunner.request

    async def slow_request(self, messages, base, *args):
        if not base["question_id"].startswith("warmup"):
            await asyncio.sleep(0.12)
        return await original(self, messages, base, *args)

    monkeypatch.setattr(stress.StressRunner, "request", slow_request)
    assert run(url, tmp_path, "--arrival", "open", "--request-rates", "25", "--duration", "0.2",
               "--warmup-students", "1") == 0
    assert not (tmp_path / "results" / "stress").exists()
    directory = next((tmp_path / "results" / "stress_extra" / "ornith9b-bf16-base.off.mtp1").iterdir())
    records = [json.loads(s) for s in (directory / "steps" / "001-rate25" / "records.jsonl").read_text().splitlines()]
    assert len(records) == 5
    assert records[1]["scheduled_epoch"] - records[0]["scheduled_epoch"] == pytest.approx(0.04, abs=0.001)
    assert max(r["arrival_lag_s"] for r in records) < 0.10  # closed loop would lag by at least .12 s
    assert all(r["total_s"] >= 0.12 for r in records)
    summary = json.loads((directory / "summary.json").read_text())
    assert summary["complete"] and summary["max_request_rate"] == 25
    assert "max_students" not in summary and (directory / "rates.csv").exists()


def test_failed_warmup_is_reported_and_ends_ramp_without_measured_requests(server, tmp_path, monkeypatch):
    _, url = server
    original = stress.StressRunner.request

    async def broken_warmup(self, messages, base, *args):
        rec = await original(self, messages, base, *args)
        if base["question_id"].startswith("warmup"):
            rec["error"] = "HTTP 500 during warm-up"
        return rec

    monkeypatch.setattr(stress.StressRunner, "request", broken_warmup)
    assert run(url, tmp_path, "--start-students", "1", "--max-students", "8") == 0
    directory = next((tmp_path / "results" / "stress" / "ornith9b-bf16-base.off.mtp1").iterdir())
    assert json.loads((directory / "summary.json").read_text())["end_rule"] == "error"
    assert (directory / "steps" / "001-students1" / "records.jsonl").read_text() == ""


def test_timed_out_requests_fail_and_finish_in_bounded_time(server, tmp_path, monkeypatch):
    _, url = server
    original = stress.run_request

    async def hanging_request(client, model, messages, base, **kwargs):
        if base["question_id"].startswith("warmup"):
            return await original(client, model, messages, base, **kwargs)
        await asyncio.sleep(10)

    monkeypatch.setattr(stress, "run_request", hanging_request)
    assert run(url, tmp_path, "--start-students", "1", "--max-students", "1",
               "--questions-per-student", "1", "--request-timeout", "0.05") == 0
    directory = next((tmp_path / "results" / "stress" / "ornith9b-bf16-base.off.mtp1").iterdir())
    summary = json.loads((directory / "summary.json").read_text())
    assert summary["end_rule"] == "error" and summary["max_students"] == 0
    record = json.loads((directory / "steps" / "001-students1" / "records.jsonl").read_text())
    assert record["error"].startswith("TimeoutError") and record["total_s"] < 1


def test_deadline_keeps_partial_artifacts_and_does_not_claim_complete_capacity(server, tmp_path, monkeypatch):
    import time

    _, url = server
    original = stress.StressRunner.request

    async def expire_after_answer(self, messages, base, *args):
        rec = await original(self, messages, base, *args)
        if not base["question_id"].startswith("warmup"):
            self.a.deadline_epoch = time.time() - 1
        return rec

    monkeypatch.setattr(stress.StressRunner, "request", expire_after_answer)
    assert run(url, tmp_path, "--start-students", "1", "--max-students", "1",
               "--questions-per-student", "3") == 1
    directory = next((tmp_path / "results" / "stress" / "ornith9b-bf16-base.off.mtp1").iterdir())
    summary = json.loads((directory / "summary.json").read_text())
    assert not summary["complete"] and summary["max_students"] == 0
    assert len((directory / "steps" / "001-students1" / "records.jsonl").read_text().splitlines()) == 1


def test_open_loop_throughput_window_covers_entire_offered_interval(server, tmp_path):
    _, url = server
    assert run(url, tmp_path, "--arrival", "open", "--request-rates", "2", "--duration", "0.2",
               "--warmup-students", "1") == 0
    directory = next((tmp_path / "results" / "stress_extra" / "ornith9b-bf16-base.off.mtp1").iterdir())
    measured = json.loads((directory / "steps" / "001-rate2" / "step_meta.json").read_text())
    assert measured["n_done"] == 1 and measured["wall_s"] >= 0.2


def test_tools_option_keeps_tool_round_trip_in_records(server, tmp_path, monkeypatch):
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    from sweep.client import stream_chat

    _, url = server

    async def through_tool(client, model, messages, extra_body, session, *, max_tokens, seed, temperature):
        assert session == "mcp-test-session"
        result = await stream_chat(client, model, messages, max_tokens=max_tokens, extra_body=extra_body,
                                   sampling={"temperature": temperature}, seed=seed)
        result.update(tool_calls=[{"tool": "calculator", "args": {"expr": "2+2"}, "rtt_s": 0.02, "ok": True}],
                      tool_time_s=0.02)
        result["total_s"] += 0.02
        return result

    @asynccontextmanager
    async def session(enabled):
        assert enabled
        yield SimpleNamespace(run_with_tools=through_tool), "mcp-test-session"

    monkeypatch.setattr(stress.run_eval, "tool_session", session)
    assert run(url, tmp_path, "--option", "tools", "--start-students", "1", "--max-students", "1",
               "--questions-per-student", "1") == 0
    directory = next((tmp_path / "results" / "stress" / "ornith9b-bf16-base.off.mtp1.tools").iterdir())
    record = json.loads((directory / "steps" / "001-students1" / "records.jsonl").read_text())
    assert record["tool_calls"] == [{"tool": "calculator", "args": {"expr": "2+2"}, "rtt_s": 0.02, "ok": True}]
    assert record["tool_time_s"] == 0.02 and record["total_s"] >= 0.02


def test_missing_preemption_measurements_cannot_pass_capacity_step(server, tmp_path, monkeypatch):
    _, url = server
    snapshot = stress.serverstats.metrics_snapshot

    def missing_preemptions(*args, **kwargs):
        return {k: v for k, v in snapshot(*args, **kwargs).items() if "preemption" not in k}

    monkeypatch.setattr(stress.serverstats, "metrics_snapshot", missing_preemptions)
    assert run(url, tmp_path, "--start-students", "1", "--max-students", "1",
               "--questions-per-student", "1") == 0
    directory = next((tmp_path / "results" / "stress" / "ornith9b-bf16-base.off.mtp1").iterdir())
    summary = json.loads((directory / "summary.json").read_text())
    measured = json.loads((directory / "steps" / "001-students1" / "step_meta.json").read_text())
    assert summary["max_students"] == 0 and summary["end_rule"] == "error"
    assert "preemption" in measured["metrics_error"]


def test_cap8k_changes_only_high_level_cap(server, tmp_path):
    _, url = server
    budgets = tmp_path / "budgets.json"
    budgets.write_text(json.dumps({"ornith9b": {"p25": 40, "median": 80}}))
    assert run(url, tmp_path, "--levels", "medium", "--option", "cap8k", "--budgets", str(budgets),
               "--questions-per-student", "1", "--start-students", "1", "--max-students", "1") == 0
    directory = next((tmp_path / "results" / "stress" / "ornith9b-bf16-base.medium.mtp1.cap8k").iterdir())
    record = json.loads((directory / "steps" / "001-students1" / "records.jsonl").read_text())
    assert record["cap_tokens"] == 4096 and record["budget_tokens"] == 80


def test_serving_push_options_require_ornith_checkpoint():
    with pytest.raises(SystemExit) as exc:
        stress.parse_args(["--base-url", "http://localhost/v1", "--ckpt", "swift27b-bf16-base",
                           "--k", "0", "--option", "bo3"])
    assert exc.value.code == 2


def test_open_loop_visits_fixed_rates_even_when_they_do_not_double(server, tmp_path):
    _, url = server
    assert run(url, tmp_path, "--arrival", "open", "--request-rates", "1,1.1,1.2", "--duration", "0.1",
               "--warmup-students", "1") == 0
    directory = next((tmp_path / "results" / "stress_extra" / "ornith9b-bf16-base.off.mtp1").iterdir())
    summary = json.loads((directory / "summary.json").read_text())
    assert summary["n_steps"] == 3 and summary["max_request_rate"] == 1.2
    assert summary["end_rule"] == "max"
