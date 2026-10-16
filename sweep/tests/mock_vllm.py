"""A tiny stand-in for a vLLM OpenAI server, enough for run_eval end-to-end tests.

Endpoints: GET /v1/models, /version, /health, /metrics; POST /tokenize, /v1/chat/completions
(streaming only). Answers are deterministic functions of the last user message. Thinking is on
unless chat_template_kwargs.enable_thinking is false; it lasts min(thinking_token_budget, 40)
tokens. Spec-decode counters grow with every request, as with MTP 1.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class State:
    def __init__(self, model: str):
        self.model = model
        self.lock = threading.Lock()
        self.drafts = self.accepted = 0
        self.bodies: list[dict] = []


def make_handler(st: State):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path == "/v1/models":
                self._json({"data": [{"id": st.model, "max_model_len": 16384}]})
            elif self.path == "/version":
                self._json({"version": "mock"})
            elif self.path == "/health":
                self._json({})
            elif self.path == "/metrics":
                with st.lock:
                    t = ('vllm:num_preemptions_total{engine="0"} 0\n'
                         f'vllm:spec_decode_num_drafts_total{{engine="0",model_name="{st.model}"}} {st.drafts}\n'
                         f'vllm:spec_decode_num_draft_tokens_total{{engine="0",model_name="{st.model}"}} {st.drafts}\n'
                         f'vllm:spec_decode_num_accepted_tokens_total{{engine="0",model_name="{st.model}"}} {st.accepted}\n'
                         f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{engine="0",model_name="{st.model}",position="0"}} {st.accepted}\n')
                b = t.encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
            else:
                self._json({"error": "nope"}, 404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/tokenize":
                self._json({"count": len(json.dumps(body["messages"])) // 4})
                return
            if self.path != "/v1/chat/completions":
                self._json({"error": "nope"}, 404)
                return
            n_samples = body.get("n", 1)
            with st.lock:
                st.bodies.append(body)
                st.drafts += 10 * n_samples
                st.accepted += 8 * n_samples
            user = body["messages"][-1]["content"]
            think_on = (body.get("chat_template_kwargs") or {}).get("enable_thinking", True)
            budget = body.get("thinking_token_budget")
            n_think = min(budget, 40) if think_on and budget is not None else (40 if think_on else 0)
            words = [f"w{i}" for i in range(5)] + [str(len(user))]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def send(delta, finish=None, usage=None, index=0):
                ch = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": st.model,
                      "choices": [] if usage else [{"index": index, "delta": delta, "finish_reason": finish}]}
                if usage:
                    ch["usage"] = usage
                self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode())
                self.wfile.flush()

            for sample in range(n_samples):
                send({"role": "assistant", "content": ""}, index=sample)
                for i in range(0, n_think, 4):          # 4 tokens per chunk, like MTP
                    send({"reasoning": "t" * min(4, n_think - i)}, index=sample)
                for w in words:
                    send({"content": w + " "}, index=sample)
                send({}, finish="stop", index=sample)
            completion = n_samples * (n_think + len(words))
            send(None, usage={"prompt_tokens": 50, "completion_tokens": completion,
                              "total_tokens": 50 + completion,
                              "completion_tokens_details": {"reasoning_tokens": n_samples * n_think}})
            self.wfile.write(b"data: [DONE]\n\n")
    return H


def start(model: str = "ornith9b-bf16-base"):
    st = State(model)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(st))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, st, f"http://127.0.0.1:{srv.server_address[1]}/v1"
