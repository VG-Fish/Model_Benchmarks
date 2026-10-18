"""Capacity evidence from real SSE responses, including partial multi-sample replies."""
import asyncio
import json
import threading
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

import mock_vllm
from sweep import stress
from sweep.client import make_client, run_request


@pytest.fixture
def scripted_server():
    state = mock_vllm.State("ornith9b-bf16-base")
    state.finishes = []
    state.preemptions = [0]
    state.metric_reads = 0
    ordinary = mock_vllm.make_handler(state)

    class Handler(ordinary):
        def do_GET(self):
            if self.path != "/metrics":
                return super().do_GET()
            index = min(state.metric_reads, len(state.preemptions) - 1)
            state.metric_reads += 1
            data = f'vllm:num_preemptions_total{{engine="0"}} {state.preemptions[index]}\n'.encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return super().do_POST()
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            request_index = len(state.bodies)
            state.bodies.append(body)
            finishes = state.finishes[request_index]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def send(choices, usage=None):
                payload = {"id": "fixture", "object": "chat.completion.chunk", "created": 0,
                           "model": state.model, "choices": choices}
                if usage is not None:
                    payload["usage"] = usage
                self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())

            # Interleave all samples in a single response: a partial sample must not
            # disappear merely because two other samples supplied terminal chunks.
            for index in range(body.get("n", 1)):
                send([{"index": index, "delta": {"content": "Final answer: 5 V"}, "finish_reason": None}])
            for index, finish in enumerate(finishes):
                if finish is not None:
                    send([{"index": index, "delta": {}, "finish_reason": finish}])
            send([], {"prompt_tokens": 12, "completion_tokens": 9 * body.get("n", 1),
                      "completion_tokens_details": {"reasoning_tokens": 0}})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield SimpleNamespace(state=state, url=f"http://127.0.0.1:{http.server_address[1]}/v1")
    http.shutdown()
    http.server_close()


def run_capacity(server, tmp_path, *, option=None):
    questions = tmp_path / "questions.jsonl"
    questions.write_text(json.dumps({"id": "q", "messages": [{"role": "user", "content": "5 volts?"}],
                                    "grading": {"type": "exact", "answer": "5 V"}}) + "\n")
    argv = ["--base-url", server.url, "--ckpt", "ornith9b-bf16-base", "--k", "0", "--levels", "off",
            "--eval-file", str(questions), "--results-root", str(tmp_path / "results"),
            "--questions-per-student", "1", "--start-students", "1", "--max-students", "1",
            "--metrics-interval", "60"]
    if option:
        argv.extend(["--option", option])
    assert asyncio.run(stress.amain(stress.parse_args(argv))) == 0
    directory = next((tmp_path / "results" / "stress").glob("*/*"))
    step_directory = directory / "steps" / "001-students1"
    return (json.loads((directory / "summary.json").read_text()),
            json.loads((step_directory / "records.jsonl").read_text()),
            json.loads((step_directory / "step_meta.json").read_text()))


@pytest.mark.parametrize("option, finishes", [
    (None, ("length",)),
    ("bo3", ("stop", "length", "stop")),
])
def test_truncated_sample_cannot_establish_natural_completion_capacity(scripted_server, tmp_path, option, finishes):
    # A regression that accepts length termination would report one passing student.
    scripted_server.state.finishes = [("stop",) * len(finishes), finishes]
    summary, record, measured = run_capacity(scripted_server, tmp_path, option=option)
    assert summary["complete"]
    assert summary["max_students"] == 0
    assert summary["end_rule"] == "error"
    assert measured["n_errors"] == 1
    assert "natural" in record["error"]
    assert record["answer_text"] == "Final answer: 5 V"  # retain diagnostic text


def test_preemption_counter_reset_cannot_establish_capacity(scripted_server, tmp_path):
    # The server can restart while serving requests; a negative delta proves no
    # trustworthy preemption count even if both requests answered successfully.
    scripted_server.state.finishes = [("stop",), ("stop",)]
    scripted_server.state.preemptions = [7, 0]
    summary, record, measured = run_capacity(scripted_server, tmp_path)
    assert not record["error"]
    assert summary["max_students"] == 0
    assert summary["end_rule"] == "error"
    assert measured["metrics_counter_reset"]
    assert measured["preemptions"] is None
    assert "reset" in measured["metrics_error"]


def test_capped_warmup_does_not_invalidate_naturally_finished_capacity(scripted_server, tmp_path):
    scripted_server.state.finishes = [("length",), ("stop",)]
    summary, record, measured = run_capacity(scripted_server, tmp_path)
    assert summary["complete"]
    assert summary["max_students"] == 1
    assert summary["end_rule"] == "max"
    assert measured["warmup"]["errors"] == 0
    assert measured["n_done"] == 1
    assert not record["error"]


def test_missing_finish_in_one_sample_records_failure_and_all_usage(scripted_server):
    scripted_server.state.finishes = [("stop", "stop", None)]

    async def request():
        async with make_client(scripted_server.url) as client:
            return await run_request(client, "ornith9b-bf16-base", [{"role": "user", "content": "5 volts?"}],
                                     {"question_id": "q", "cap_tokens": 4096}, max_tokens=100,
                                     extra_body=None, sampling={"temperature": 1}, seed=2, n=3)

    record = asyncio.run(request())
    assert record["error"] == "incomplete_stream"
    assert record["n_samples"] == 3
    assert record["answer_tokens"] == 27
    assert record["reasoning_tokens"] == 0
    assert [sample["finish_reason"] for sample in record["samples"]] == ["stop", "stop", ""]
    assert record["vote"]["counts"] == [3, 3, 3]
    assert record["total_s"] >= record["ttfa_s"] >= record["ttft_s"]
