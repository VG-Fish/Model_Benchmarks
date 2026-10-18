"""A real calculator failure can be corrected without losing cost or budget evidence."""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from sweep.client import make_client, to_record
from sweep.stress_lib import evaluate_step
from sweep.tools.loop import run_with_tools
from sweep.tools.mcp_client import MCPToolbox


def test_real_calculator_error_recovery_retains_costs_and_global_budgets():
    requests = []

    def completion(body):
        requests.append(body)
        index = len(requests) - 1
        if index < 2:
            expression = ("1/0", "10/2")[index]
            delta = {"reasoning_content": ("Compute the quotient.", "Correct the expression.")[index],
                     "tool_calls": [{"index": 0, "id": f"call{index}", "type": "function",
                                     "function": {"name": "calculate", "arguments": json.dumps({"expression": expression})}}]}
            finish = "tool_calls"
        else:
            delta, finish = {"content": "Final answer: 5 V"}, "stop"
        chunks = [
            {"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]},
            {"choices": [], "usage": {"prompt_tokens": (100, 140, 200)[index],
                                       "completion_tokens": (12, 9, 3)[index],
                                       "completion_tokens_details": {"reasoning_tokens": (4, 2, 0)[index]}}},
        ]
        payload = "".join("data: " + json.dumps({"id": "scripted", "object": "chat.completion.chunk",
                                                 "created": 0, "model": "m", **chunk}) + "\n\n"
                          for chunk in chunks) + "data: [DONE]\n\n"
        return payload.encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            payload = completion(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(payload)
            self.wfile.flush()

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()

    async def exercise():
        async with make_client(f"http://127.0.0.1:{http.server_address[1]}/v1") as client:
            async with MCPToolbox(only=["calculator"]) as tools:
                return await run_with_tools(client, "m", [{"role": "user", "content": "10/2 volts?"}],
                                            {"thinking_token_budget": 6,
                                             "chat_template_kwargs": {"enable_thinking": True}},
                                            tools, max_tokens=30, seed=0)

    try:
        result = asyncio.run(exercise())
    finally:
        http.shutdown()
        http.server_close()
    assert result["answer_text"] == "Final answer: 5 V"
    assert result["finish_reason"] == "stop"
    assert not result["error"]
    assert [(call["ok"], call["result"]) for call in result["tool_calls"]] == [
        (False, "Error: division by zero"), (True, "5")]
    assert result["reasoning_tokens"] == 6
    assert result["answer_tokens"] == 18
    assert result["prompt_tokens"] == 440
    assert result["tool_time_s"] > 0
    assert result["total_s"] >= result["ttfa_s"] > result["ttft_s"]
    assert result["tool_time_s"] <= result["total_s"]
    # These are the actual requests emitted through the OpenAI SDK, not a call
    # count on a fake toolbox: budget regeneration would break these literals.
    assert [request["max_tokens"] for request in requests] == [30, 18, 9]
    assert [request.get("thinking_token_budget") for request in requests] == [6, 2, None]
    assert requests[2]["chat_template_kwargs"]["enable_thinking"] is False
    assert requests[1]["messages"][-1]["content"] == "Error: division by zero"
    assert requests[2]["messages"][-1]["content"] == "5"
    record = to_record({"question_id": "q"}, result, max_tokens=30)
    step = evaluate_step(1, [record], result["total_s"], {"preemptions": 0})
    assert step.passed and step.errors == 0
