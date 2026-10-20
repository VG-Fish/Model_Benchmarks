"""Additional models must retain native reasoning controls and honest measured artifacts."""
import asyncio
import hashlib
import importlib
import importlib.util
import json
import threading
import time
from http.server import ThreadingHTTPServer

import pytest

pytest.importorskip("openai")
import mock_vllm


def runner():
    assert importlib.util.find_spec("sweep.additional_eval") is not None, "model-aware runner is missing"
    return importlib.import_module("sweep.additional_eval")


@pytest.fixture
def endpoint():
    state = mock_vllm.State("new-model")
    state.failure = None
    original = mock_vllm.make_handler(state)

    class Writer:
        def __init__(self, target):
            self.target = target

        def __getattr__(self, name):
            return getattr(self.target, name)

        def write(self, data):
            measured = state.bodies and state.bodies[-1]["messages"][-1]["content"].startswith("Q")
            if measured and data.startswith(b"data: {"):
                chunk = json.loads(data[6:])
                for choice in chunk.get("choices", []):
                    if state.failure == "length" and choice.get("finish_reason") == "stop":
                        choice["finish_reason"] = "length"
                    if state.failure == "empty" and choice.get("delta", {}).get("content"):
                        choice["delta"]["content"] = ""
                if state.failure == "answer_cap" and chunk.get("usage"):
                    chunk["usage"]["completion_tokens"] += 2048
                data = f"data: {json.dumps(chunk)}\n\n".encode()
            return self.target.write(data)

    class Handler(original):
        def do_POST(self):
            if state.failure == "tokenize" and self.path == "/tokenize":
                self.rfile.read(int(self.headers["Content-Length"]))
                return self._json({"error": "tokenizer unavailable"}, 500)
            if state.failure == "warmup" and self.path == "/v1/chat/completions":
                self.rfile.read(int(self.headers["Content-Length"]))
                return self._json({"error": "model unavailable"}, 500)
            previous = self.wfile
            self.wfile = Writer(previous)
            try:
                return super().do_POST()
            finally:
                self.wfile = previous

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield state, f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()
    server.server_close()


def arguments(tmp_path, url, *extra):
    source = tmp_path / "eval.jsonl"
    items = [{"id": f"q{i}", "category": "arithmetic", "messages": [
        {"role": "system", "content": "Check the student's answer."},
        {"role": "user", "content": f"Q{i}"}],
        "grading": {"type": "exact", "answers": ["w0 w1 w2 w3 w4 2"]}} for i in range(3)]
    source.write_text("".join(json.dumps(item) + "\n" for item in items))
    return runner().parse_args(["--model", "/weights/new-model", "--checkpoint-key", "new-model",
        "--family", "qwen", "--fmt", "bf16", "--parser", "qwen3", "--mode", "direct",
        "--base-url", url, "--eval-file", str(source), "--out-root", str(tmp_path / "results"),
        "--concurrency", "2", *extra])


def saved_run(tmp_path):
    runs = list((tmp_path / "results" / "runs").glob("*/*"))
    assert len(runs) == 1
    return runs[0]


def test_direct_model_grades_only_eval_answers_and_sends_no_thinking_budget(endpoint, tmp_path):
    # Catches forcing generic thinking onto direct models or leaking warmup answers into scores.
    state, url = endpoint
    args = arguments(tmp_path, url)
    assert asyncio.run(runner().run(args)) == 0
    directory = saved_run(tmp_path)
    meta = json.loads((directory / "run_meta.json").read_text())
    records = [json.loads(line) for line in (directory / "records.jsonl").read_text().splitlines()]
    summary = json.loads((directory / "summary.json").read_text())
    assert meta["mode"] == "direct" and meta["level"] == "direct" and meta["mechanism"] == "off"
    assert meta["complete"] and meta["n_done"] == 3 and meta["warmup"]["n"] == 2
    assert meta["eval_sha256"] == hashlib.sha256(args.eval_file.read_bytes()).hexdigest()
    assert {row["question_id"] for row in records} == {"q0", "q1", "q2"}
    assert all(row["max_tokens"] == 2048 and row["reasoning_tokens"] == 0 for row in records)
    assert summary["eval_score"] == 1.0 and summary["n_graded"] == 3
    assert all(body["chat_template_kwargs"] == {"enable_thinking": False} for body in state.bodies)
    assert all("thinking_token_budget" not in body for body in state.bodies)


def test_gptoss_native_low_preserves_reasoning_and_final_in_separate_channels(endpoint, tmp_path):
    # Catches calling GPT-OSS "off", grading analysis as the answer, or omitting reasoning latency.
    state, url = endpoint
    args = arguments(tmp_path, url, "--family", "gptoss", "--mode", "native-low",
                     "--parser", "openai_gptoss", "--thinking-cap", "64", "--seed", "7")
    assert asyncio.run(runner().run(args)) == 0
    directory = saved_run(tmp_path)
    meta = json.loads((directory / "run_meta.json").read_text())
    records = [json.loads(line) for line in (directory / "records.jsonl").read_text().splitlines()]
    assert meta["level"] == "native-low" and meta["mechanism"] == "native_effort"
    assert meta["seeds"] == [7] and meta["reasoning_effort"] == "low"
    assert ".native-low.mtp0" in meta["config_id"] and "off" not in meta["config_id"]
    assert all(row["reasoning_text"] == "t" * 40 for row in records)
    assert all(row["answer_text"].strip() == "w0 w1 w2 w3 w4 2" for row in records)
    assert all(row["max_tokens"] == 2112 and row["total_s"] >= row["ttfa_s"] >= row["ttft_s"] for row in records)
    assert all(body["reasoning_effort"] == "low" and "thinking_token_budget" not in body for body in state.bodies)
    assert meta["requested_thinking_cap_tokens"] == 64 and meta["thinking_cap_enforced"] is False
    assert all(not body.get("chat_template_kwargs", {}).get("enable_thinking") is False for body in state.bodies)
    assert json.loads((directory / "summary.json").read_text())["eval_score"] == 1.0


@pytest.mark.parametrize("family", ["liquid", "deepseek", "phi"])
def test_native_reasoning_models_are_never_labeled_or_requested_as_off(endpoint, tmp_path, family):
    # Catches applying Qwen's unsupported thinking-off switch to always-reasoning models.
    state, url = endpoint
    args = arguments(tmp_path, url, "--family", family, "--mode", "native", "--parser", "deepseek_r1")
    assert asyncio.run(runner().run(args)) == 0
    meta = json.loads((saved_run(tmp_path) / "run_meta.json").read_text())
    assert meta["mechanism"] == "native_reasoning" and meta["level"] == "native"
    assert meta["cap_tokens"] is None and meta["requested_thinking_cap_tokens"] == 4096
    assert meta["thinking_cap_enforced"] is False and meta["answer_max_tokens"] == 2048
    measured = [body for body in state.bodies if body["messages"][-1]["content"].startswith("Q")]
    assert len(measured) == 3 and all(body["max_tokens"] == 6144 for body in measured)
    assert meta["warmup"]["max_tokens"] == 6144
    assert all("thinking_token_budget" not in body for body in state.bodies)
    assert all("enable_thinking" not in body.get("chat_template_kwargs", {}) for body in state.bodies)


@pytest.mark.parametrize("extra", [
    ["--family", "gptoss", "--mode", "off"],
    ["--family", "liquid", "--mode", "direct"],
    ["--family", "phi", "--mode", "off"],
    ["--family", "deepseek", "--mode", "direct"],
    ["--checkpoint-key", "../escape"], ["--answer-cap", "0"], ["--thinking-cap", "0"],
    ["--seed", "-1"], ["--sampling", "card"],
])
def test_invalid_or_unverified_modes_fail_before_serving(tmp_path, extra):
    # Catches silently testing a different mode, unsafe paths, and card runs without publisher settings.
    with pytest.raises(SystemExit):
        arguments(tmp_path, "http://127.0.0.1:1/v1", *extra)


@pytest.mark.parametrize("failure,reason", [("warmup", "warmup_failed"), ("tokenize", "preflight_failed")])
def test_failed_initialization_saves_incomplete_ungraded_diagnostics(endpoint, tmp_path, failure, reason):
    state, url = endpoint
    state.failure = failure
    args = arguments(tmp_path, url)
    assert asyncio.run(runner().run(args)) == 1
    directory = saved_run(tmp_path)
    meta = json.loads((directory / "run_meta.json").read_text())
    assert meta["complete"] is False and meta["n_done"] == 0 and meta["stop_reason"] == reason
    assert (directory / "records.jsonl").read_text() == "" and not (directory / "grades.jsonl").exists()


def test_smoke_subset_is_labeled_and_does_not_claim_full_eval(endpoint, tmp_path, capsys):
    _, url = endpoint
    args = arguments(tmp_path, url, "--kind", "smoke", "--limit", "1")
    assert asyncio.run(runner().run(args)) == 0
    directory = saved_run(tmp_path)
    meta = json.loads((directory / "run_meta.json").read_text())
    assert directory.name.startswith("smoke-") and meta["kind"] == "smoke"
    assert meta["n_questions"] == 1 and meta["n_eval_questions"] == 3
    result = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert result["run_dir"] == str(directory) and result["complete"] is True and result["score"] == 1.0


def test_expired_deadline_creates_diagnostic_without_generating(endpoint, tmp_path):
    state, url = endpoint
    args = arguments(tmp_path, url, "--deadline-epoch", str(time.time() - 1))
    assert asyncio.run(runner().run(args)) == 1
    meta = json.loads((saved_run(tmp_path) / "run_meta.json").read_text())
    assert meta["stop_reason"] == "deadline" and meta["n_done"] == 0 and state.bodies == []


def test_direct_qwen_cannot_drop_its_only_disabling_control(tmp_path):
    # Catches an explicit empty manifest body accidentally restoring Qwen's default reasoning.
    with pytest.raises(SystemExit):
        arguments(tmp_path, "http://127.0.0.1:1/v1", "--request-extras", "{}")


def test_short_eval_cannot_be_presented_as_a_full_eval(tmp_path):
    # Catches a smoke invocation being accepted under the full-eval kind.
    with pytest.raises(SystemExit):
        arguments(tmp_path, "http://127.0.0.1:1/v1", "--limit", "3")


def test_eval_mutation_during_preflight_does_not_grade_different_questions(endpoint, tmp_path):
    # Catches hashing at the end or grading against a file that changed after question loading.
    _, url = endpoint
    args = arguments(tmp_path, url)
    original_hash = hashlib.sha256(args.eval_file.read_bytes()).hexdigest()

    def tokens(*_):
        args.eval_file.write_text(args.eval_file.read_text().replace('"Q0"', '"CHANGED"'))
        return 30

    assert asyncio.run(runner().run(args, prompt_token_counter=tokens)) == 1
    directory = saved_run(tmp_path)
    meta = json.loads((directory / "run_meta.json").read_text())
    assert meta["eval_sha256"] == original_hash and meta["complete"] is False
    assert meta["stop_reason"] == "eval_changed" and not (directory / "grades.jsonl").exists()


def test_server_parser_mismatch_is_rejected_before_warmup(endpoint, tmp_path):
    # Catches trusting a manifest parser label while a different server parser consumes the answer.
    state, url = endpoint
    server_dir = tmp_path / "server"
    server_dir.mkdir()
    (server_dir / "serve_args.txt").write_text("--reasoning-parser\nopenai_gptoss\n")
    args = arguments(tmp_path, url, "--server-dir", str(server_dir))
    with pytest.raises(ValueError, match="parser"):
        asyncio.run(runner().run(args))
    assert state.bodies == []


def test_explicitly_verified_reasoning_budget_is_sent_and_reported(endpoint, tmp_path):
    # Catches dropping a verified opt-in budget or claiming an unsupported default is enforced.
    state, url = endpoint
    args = arguments(tmp_path, url, "--family", "lfm2", "--mode", "native", "--parser", "qwen3",
                     "--thinking-cap", "32", "--enforce-thinking-cap")
    assert asyncio.run(runner().run(args)) == 0
    meta = json.loads((saved_run(tmp_path) / "run_meta.json").read_text())
    assert meta["thinking_cap_enforced"] is True and meta["cap_tokens"] == 32
    assert all(body["thinking_token_budget"] == 32 for body in state.bodies)


@pytest.mark.parametrize("failure,error", [("length", "nonterminal_answer: length"),
                                          ("empty", "empty_answer"),
                                          ("answer_cap", "answer_cap_exceeded")])
def test_invalid_final_answers_remain_measured_and_count_wrong(endpoint, tmp_path, failure, error):
    # Catches hiding capped/analysis-only responses by discarding the whole model's measured scores.
    state, url = endpoint
    state.failure = failure
    args = arguments(tmp_path, url, "--family", "deepseek_r1", "--mode", "native",
                     "--parser", "deepseek_r1")
    assert asyncio.run(runner().run(args)) == 1
    directory = saved_run(tmp_path)
    meta = json.loads((directory / "run_meta.json").read_text())
    records = [json.loads(line) for line in (directory / "records.jsonl").read_text().splitlines()]
    summary = json.loads((directory / "summary.json").read_text())
    assert meta["complete"] is True and meta["n_done"] == 3 and meta["n_errors"] == 3
    assert meta["error_counts"] == {error: 3}
    assert len(records) == 3 and all(record["error"] == error for record in records)
    assert all(record["reasoning_text"] == "t" * 40 and record["total_s"] >= record["ttft_s"] for record in records)
    assert summary["eval_score"] == 0.0 and summary["n_graded"] == 3
    assert (directory / "grades.jsonl").exists()


@pytest.mark.parametrize("family,extras,mechanism", [
    ("granite", {}, "direct"), ("mistral", {}, "direct"), ("llama", {}, "direct"),
    ("mistral", {"reasoning_effort": "none", "chat_template_kwargs": {"reasoning_effort": "none"}}, "off")])
def test_instruction_models_preserve_their_documented_controls(endpoint, tmp_path, family, extras, mechanism):
    # Catches inventing Qwen thinking controls for independent instruction-model templates.
    state, url = endpoint
    args = arguments(tmp_path, url, "--family", family, "--parser", "none",
                     "--request-extras", json.dumps(extras))
    assert asyncio.run(runner().run(args)) == 0
    meta = json.loads((saved_run(tmp_path) / "run_meta.json").read_text())
    assert meta["request_extras"] == extras and meta["mechanism"] == mechanism
    assert all(body.get("chat_template_kwargs", {}) == extras.get("chat_template_kwargs", {}) for body in state.bodies)


@pytest.mark.parametrize("hf_config,native_config,source,quant_field,quantization,dtype", [
    (None, {"dtype": "bfloat16", "quantization_config": {"quant_method": "compressed-tensors"}},
     "params.json", "quantization_config", {"quant_method": "compressed-tensors"}, "bfloat16"),
    (None, {"dtype": "bfloat16", "quantization": {"qformat_weight": "fp8_e4m3", "qscheme_act": "NO_SCALES"}},
     "params.json", "quantization", {"qformat_weight": "fp8_e4m3", "qscheme_act": "NO_SCALES"}, "bfloat16"),
    ({"text_config": {"dtype": "float16"}, "quantization_config": {"quant_method": "fp8"}},
     {"dtype": "bfloat16", "quantization": {"qformat_weight": "nvfp4"}},
     "config.json", "quantization_config", {"quant_method": "fp8"}, "float16"),
    ("malformed JSON", {"torch_dtype": "bfloat16", "quantization": {"qformat_weight": "fp8_e4m3"}},
     "params.json", "quantization", {"qformat_weight": "fp8_e4m3"}, "bfloat16"),
])
def test_native_mistral_configuration_provenance_is_retained(
        endpoint, tmp_path, hf_config, native_config, source, quant_field, quantization, dtype):
    # Catches losing native params.json quantization, or letting it override a usable HF config.
    _, url = endpoint
    checkpoint = tmp_path / "native-checkpoint"
    checkpoint.mkdir()
    if hf_config is not None:
        (checkpoint / "config.json").write_text(
            hf_config if isinstance(hf_config, str) else json.dumps(hf_config))
    (checkpoint / "params.json").write_text(json.dumps(native_config))
    args = arguments(tmp_path, url, "--model", str(checkpoint), "--family", "mistral",
                     "--parser", "none", "--request-extras", "{}")
    assert asyncio.run(runner().run(args)) == 0
    runtime = json.loads((saved_run(tmp_path) / "run_meta.json").read_text())["runtime"]
    assert runtime.get("config_source_file") == source
    assert runtime.get("quantization_source_field") == quant_field
    assert runtime["quantization_config"] == quantization
    assert runtime["model_dtype"] == dtype
