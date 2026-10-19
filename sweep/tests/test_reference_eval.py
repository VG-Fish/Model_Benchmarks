"""Standalone checkpoints retain the sweep's measurements and grading contracts."""
import asyncio
import hashlib
import importlib
import importlib.util
import json
import time
import threading
import tempfile
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

pytest.importorskip("openai")
import mock_vllm


def runner():
    assert importlib.util.find_spec("sweep.reference_eval") is not None, "reference runner is missing"
    return importlib.import_module("sweep.reference_eval")


@pytest.fixture
def reference_server():
    state = mock_vllm.State("qwen38-fp8")
    state.failure = None
    original = mock_vllm.make_handler(state)

    class Handler(original):
        def do_POST(self):
            if state.failure == "tokenize" and self.path == "/tokenize":
                self.rfile.read(int(self.headers["Content-Length"]))
                return self._json({"error": "tokenizer unavailable"}, 500)
            if state.failure == "warmup" and self.path == "/v1/chat/completions":
                self.rfile.read(int(self.headers["Content-Length"]))
                return self._json({"error": "model unavailable"}, 500)
            return super().do_POST()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    yield state, url
    server.shutdown()
    server.server_close()


def arguments(tmp_path, url, *extra):
    source = tmp_path / "eval.jsonl"
    items = [{"id": f"q{i}", "category": "arithmetic", "messages": [
        {"role": "system", "content": "Check the student's answer."},
        {"role": "user", "content": f"Q{i}"}],
        "grading": {"type": "exact", "answers": ["w0 w1 w2 w3 w4 2"]}} for i in range(3)]
    source.write_text("".join(json.dumps(item) + "\n" for item in items))
    return runner().parse_args(["--model", "/weights/qwen38-fp8", "--served-name", "qwen38-fp8",
        "--model-label", "qwen38", "--fmt", "fp8", "--parser", "qwen3", "--base-url", url,
        "--eval-file", str(source), "--results-root", str(tmp_path / "results"),
        "--concurrency", "2", *extra])


def saved_run(tmp_path):
    runs = list((tmp_path / "results" / "runs").glob("*/*"))
    assert len(runs) == 1
    return runs[0]


def test_reference_model_is_graded_with_original_format_and_no_warmup_records(reference_server, tmp_path):
    # Catches dropping reference metadata, leaking warmups, omitting grades or thinking-off controls.
    state, url = reference_server
    args = arguments(tmp_path, url)
    assert asyncio.run(runner().run(args)) == 0
    run = saved_run(tmp_path)
    meta = json.loads((run / "run_meta.json").read_text())
    records = [json.loads(line) for line in (run / "records.jsonl").read_text().splitlines()]
    summary = json.loads((run / "summary.json").read_text())
    assert meta["fmt"] == "fp8" and meta["checkpoint_path"] == "/weights/qwen38-fp8"
    assert meta["model"] == "qwen38" and meta["k"] == 0 and meta["level"] == "off"
    assert meta["complete"] and meta["n_questions"] == 3 and meta["warmup"]["n"] == 2
    assert meta["eval_sha256"] == hashlib.sha256(args.eval_file.read_bytes()).hexdigest()
    assert meta["served_model_name"] == "qwen38-fp8" and meta["vllm_version"] == "mock"
    assert len(records) == 3 and {row["question_id"] for row in records} == {"q0", "q1", "q2"}
    assert all(row["reasoning_tokens"] == 0 and row["max_tokens"] == 2048 for row in records)
    assert summary["n_graded"] == 3 and summary["eval_score"] == 1.0 and not summary["grade_error"]
    assert len(state.bodies) == 5 and all(body["temperature"] == 0 for body in state.bodies)
    assert all(body["chat_template_kwargs"]["enable_thinking"] is False for body in state.bodies)
    assert all(body["messages"][0]["content"] == "Check the student's answer." for body in state.bodies)


def test_expired_deadline_preserves_incomplete_artifact_without_generation(reference_server, tmp_path):
    # Catches restarting measured work beyond the allocation's safe deadline.
    state, url = reference_server
    args = arguments(tmp_path, url, "--deadline-epoch", str(time.time() - 1))
    assert asyncio.run(runner().run(args)) == 1
    run = saved_run(tmp_path)
    meta = json.loads((run / "run_meta.json").read_text())
    assert meta["complete"] is False and meta["n_done"] == 0 and meta["stop_reason"] == "deadline"
    assert (run / "records.jsonl").read_text() == ""
    assert not (run / "grades.jsonl").exists() and state.bodies == []


def test_wrong_served_model_fails_before_any_warmup(reference_server, tmp_path):
    state, url = reference_server
    args = arguments(tmp_path, url, "--served-name", "different-model")
    with pytest.raises(ValueError, match="serves"):
        asyncio.run(runner().run(args))
    assert state.bodies == []


@pytest.mark.parametrize("failure,reason", [("warmup", "warmup_failed"), ("tokenize", "preflight_failed")])
def test_failed_warmup_or_tokenizer_keeps_incomplete_artifact(reference_server, tmp_path, failure, reason):
    # Catches interpreting failed initialization as measured model quality or losing diagnostics.
    state, url = reference_server
    state.failure = failure
    args = arguments(tmp_path, url)
    assert asyncio.run(runner().run(args)) == 1
    run = saved_run(tmp_path)
    meta = json.loads((run / "run_meta.json").read_text())
    assert meta["complete"] is False and meta["stop_reason"] == reason and meta["n_done"] == 0
    assert not (run / "grades.jsonl").exists()
    assert (run / "records.jsonl").read_text() == ""


def test_standalone_launch_keeps_cache_disabled_and_actual_weight_format(tmp_path):
    # Catches accidentally enabling speculative decoding or losing required serving flags.
    args = arguments(tmp_path, "http://127.0.0.1:8000/v1")
    flags = runner().serve_args(args, port=28000, gpu_util=0.81)
    assert flags[0] == "/weights/qwen38-fp8"
    assert flags[flags.index("--served-model-name") + 1] == "qwen38-fp8"
    assert "--no-enable-prefix-caching" in flags and "--speculative-config" not in flags
    assert flags[flags.index("--kv-cache-memory-bytes") + 1] == "32G"
    assert flags[flags.index("--max-model-len") + 1] == "16384"
    assert flags[flags.index("--gpu-memory-utilization") + 1] == "0.81"


def test_adapter_uses_distinct_base_name_and_records_tuned_identity(reference_server, tmp_path):
    # Catches serving the base in place of its adapter or labelling tuned outputs as an untuned model.
    _, url = reference_server
    args = arguments(tmp_path, url, "--adapter", "/adapters/tutor")
    flags = runner().serve_args(args, port=28000, gpu_util=0.81)
    assert flags[flags.index("--served-model-name") + 1] == "qwen38-fp8-base"
    assert "--enable-lora" in flags
    assert flags[flags.index("--lora-modules") + 1] == "qwen38-fp8=/adapters/tutor"
    assert asyncio.run(runner().run(args)) == 0
    meta = json.loads((saved_run(tmp_path) / "run_meta.json").read_text())
    assert meta["adapter_path"] == "/adapters/tutor" and meta["train"] == "qlora"


def test_eval_path_inside_checkout_remains_portable_when_results_are_pulled(reference_server, tmp_path):
    # Catches an isolated Rowdy source path preventing local grading after results are copied back.
    _, url = reference_server
    args = arguments(tmp_path, url)
    with tempfile.TemporaryDirectory(prefix="reference-test-", dir=runner().ROOT) as directory:
        source = Path(directory) / "eval.jsonl"
        source.write_bytes(args.eval_file.read_bytes())
        args.eval_file = source
        assert asyncio.run(runner().run(args)) == 0
        meta = json.loads((saved_run(tmp_path) / "run_meta.json").read_text())
        assert meta["eval_file"] == f"{Path(directory).name}/eval.jsonl"


def test_explicit_diagnostic_adapter_is_marked_without_changing_raw_accuracy(reference_server, tmp_path):
    _, url = reference_server
    args = arguments(tmp_path, url, "--adapter", "/adapters/smoke", "--diagnostic-only")
    assert asyncio.run(runner().run(args)) == 0
    directory = saved_run(tmp_path)
    assert json.loads((directory / "run_meta.json").read_text())["diagnostic_only"] is True
    assert json.loads((directory / "summary.json").read_text())["eval_score"] == 1.0


def test_runtime_identity_records_actual_dtype_flags_and_model_config(reference_server, tmp_path):
    _, url = reference_server
    directory = tmp_path / "server"
    directory.mkdir()
    (directory / "serve_args.txt").write_text("--dtype\nbfloat16\n--quantization\nfp8\n")
    args = arguments(tmp_path, url, "--server-dir", str(directory))
    model = tmp_path / "weights"
    model.mkdir()
    (model / "config.json").write_text('{"dtype":"bfloat16","quantization_config":{"quant_method":"fp8"}}')
    args.model = str(model)
    assert asyncio.run(runner().run(args)) == 0
    runtime = json.loads((saved_run(tmp_path) / "run_meta.json").read_text())["runtime"]
    assert runtime["engine"] == "vllm" and runtime["vllm_version"] == "mock"
    assert runtime["ctr_path"].endswith("/ctr") and runtime["python_executable"]
    assert runtime["dtype_flags"] == {"dtype": "bfloat16", "quantization": "fp8"}
    assert runtime["model_dtype"] == "bfloat16" and runtime["weight_format"] == "fp8"


def test_alternate_runtime_tokenizer_keeps_shared_measurements_and_marks_capacity_limits(reference_server, tmp_path):
    state, url = reference_server
    state.failure = "tokenize"
    args = arguments(tmp_path, url)

    def tokens(base_url, name, messages, extras):
        assert base_url == url and name == "qwen38-fp8"
        assert messages[-1]["content"] in {"Q0", "Q1", "Q2"}
        assert extras == {"chat_template_kwargs": {"enable_thinking": False}}
        return 20

    assert asyncio.run(runner().run(args, prompt_token_counter=tokens,
        runtime_metadata={"runtime": {"engine": "llama.cpp", "source_commit": "abc123"},
                          "capacity_comparable": False})) == 0
    meta = json.loads((saved_run(tmp_path) / "run_meta.json").read_text())
    assert meta["runtime"]["engine"] == "llama.cpp" and meta["capacity_comparable"] is False
    assert meta["eval_sha256"] == hashlib.sha256(args.eval_file.read_bytes()).hexdigest()


@pytest.mark.parametrize("extra", [["--concurrency", "0"], ["--answer-max", "0"],
    ["--model-label", "../escape"], ["--request-extras", "[]"],
    ["--request-extras", '{"temperature":1}']])
def test_invalid_profiles_are_rejected_before_run(tmp_path, extra):
    with pytest.raises(SystemExit):
        arguments(tmp_path, "http://127.0.0.1:8000/v1", *extra)
