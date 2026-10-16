"""LLM judge: strict verdict parsing, client against a mock OpenAI-compatible server, retry,
caching, self-judging refusal, and the CLI end to end with the judge on."""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sweep import grade as G  # noqa: E402
from sweep import judge as J  # noqa: E402

GOOD = '{"verdict": "correct", "score": 1, "reason": "Right."}'
BAD_ = '{"verdict": "incorrect", "score": 0, "reason": "Wrong."}'


class MockServer:
    """Minimal OpenAI-compatible server: POST /v1/chat/completions pops the next reply
    (a string is returned as message content, an int as that HTTP status)."""

    def __init__(self, replies, models=None):
        self.replies = list(replies)
        self.requests = []
        self.models = models or []
        srv = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj):
                b = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                if self.path.endswith("/models"):
                    self._send(200, {"object": "list", "data": srv.models})
                else:
                    self._send(404, {"error": "no"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                srv.requests.append({"path": self.path, "body": body,
                                     "auth": self.headers.get("Authorization")})
                r = srv.replies.pop(0) if srv.replies else GOOD
                if isinstance(r, int):
                    self._send(r, {"error": {"message": "boom"}})
                    return
                self._send(200, {"choices": [{"index": 0, "finish_reason": "stop",
                                              "message": {"role": "assistant", "content": r}}]})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server():
    made = []

    def make(replies=(), models=None):
        s = MockServer(replies, models)
        made.append(s)
        return s
    yield make
    for s in made:
        s.close()


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(J.time, "sleep", lambda s: None)


ITEM = {"id": "j1", "category": "concept",
        "messages": [{"role": "system", "content": "You are a TA."},
                     {"role": "user", "content": "Why does my input pin read random values?"}],
        "grading": {"type": "judge", "rubric": "Correct if it says the pin floats.",
                    "reference": "The input floats; add a pull-up or pull-down."}}


# ---------------------------------------------------------------- parsing

@pytest.mark.parametrize("text", [
    GOOD,
    "  " + GOOD + "\n",
    "```json\n" + GOOD + "\n```",
    "<think>hmm, it says floating</think>" + GOOD,
    '{"verdict": "partially_correct", "score": 0.5, "reason": "Half."}',
    '{"verdict": "incorrect", "score": 0.0}',
])
def test_parse_verdict_accepts(text):
    v = J.parse_verdict(text)
    assert v["verdict"] in J.VERDICTS and 0 <= v["score"] <= 1


@pytest.mark.parametrize("text", [
    None, "", "correct",
    "Here is my verdict: " + GOOD,                       # prose around the JSON
    GOOD + " Hope that helps!",
    "[" + GOOD + "]",
    '{"verdict": "right", "score": 1}',
    '{"verdict": "correct", "score": 1.5}',
    '{"verdict": "correct", "score": "1"}',
    '{"verdict": "correct", "score": true}',
    '{"verdict": "correct", "score": 0.2}',              # contradicts the verdict
    '{"verdict": "incorrect", "score": 0.9}',
    '{"verdict": "correct"}',
    '{"verdict": "correct", "score": 1, "reason": 3}',
])
def test_parse_verdict_rejects(text):
    with pytest.raises(ValueError):
        J.parse_verdict(text)


# ---------------------------------------------------------------- client

def test_judge_request_shape_and_grade(server):
    s = server([GOOD])
    j = J.Judge("judge-model", s.url, api_key="k123", extra_body={"temperature": 0.7, "top_k": 1})
    g = G.grade_answer(ITEM, "The pin is floating; add a pull-up.", judge=j)
    assert g["score"] == 1.0 and g["method"] == "judge" and g["detail"]["pass"] is True
    assert g["detail"]["verdict"] == "correct" and g["detail"]["attempts"] == 1
    (req,) = s.requests
    b = req["body"]
    assert req["path"] == "/v1/chat/completions" and req["auth"] == "Bearer k123"
    assert b["model"] == "judge-model" and b["temperature"] == 0.0 and b["top_k"] == 1
    assert b["messages"][0] == {"role": "system", "content": J.SYSTEM_PROMPT}
    user = b["messages"][1]["content"]
    assert "Why does my input pin" in user and "You are a TA." not in user
    assert "Correct if it says the pin floats." in user and "add a pull-up or pull-down" in user
    assert "The pin is floating; add a pull-up." in user


def test_judge_default_rubric_and_reasoning_stripped(server):
    s = server([BAD_])
    j = J.Judge("jm", s.url)
    it = {"id": "j2", "category": "c", "messages": [{"role": "user", "content": "Q?"}]}
    g = G.grade_answer(it, "<think>secret plan</think>Final text.", judge=j)
    assert g["score"] == 0.0 and g["detail"]["pass"] is False
    user = s.requests[0]["body"]["messages"][1]["content"]
    assert J.DEFAULT_RUBRIC in user and "secret plan" not in user and "Final text." in user


def test_judge_one_retry_then_success(server):
    s = server(["Sure! The answer is correct.", GOOD])
    j = J.Judge("jm", s.url)
    g = G.grade_answer(ITEM, "floating", judge=j)
    assert g["method"] == "judge" and g["detail"]["attempts"] == 2
    assert len(s.requests) == 2
    retry_msgs = s.requests[1]["body"]["messages"]
    assert retry_msgs[2] == {"role": "assistant", "content": "Sure! The answer is correct."}
    assert "only the JSON object" in retry_msgs[3]["content"]


def test_judge_two_bad_replies_leave_answer_ungraded(server):
    s = server(["nope", "still nope", GOOD])
    j = J.Judge("jm", s.url)
    g = G.grade_answer(ITEM, "floating", judge=j)
    assert g["score"] is None and g["method"] == "ungraded" and "judge failed" in g["detail"]["reason"]
    assert len(s.requests) == 2


def test_judge_http_errors(server):
    s = server([503, GOOD])
    assert J.Judge("jm", s.url).grade(ITEM, "x")["verdict"] == "correct"   # 5xx retried
    s2 = server([400, GOOD])
    with pytest.raises(J.JudgeError):                                       # 4xx is not
        J.Judge("jm", s2.url).grade(ITEM, "x")
    assert len(s2.requests) == 1
    with pytest.raises(J.JudgeError):
        J.Judge("jm", "http://127.0.0.1:9/v1", http_retries=0, timeout=2).grade(ITEM, "x")


def test_rule_items_never_reach_the_judge(server):
    s = server([])
    j = J.Judge("jm", s.url)
    it = {"id": "n", "category": "numeric", "messages": [{"role": "user", "content": "q"}],
          "grading": {"type": "numeric", "value": 0.047, "unit": "s", "rel_tol": 0.02}}
    assert G.grade_answer(it, "47 ms", judge=j)["method"] == "numeric"
    assert G.grade_answer(ITEM, "", judge=j)["score"] == 0.0     # empty: no judge call either
    assert s.requests == []


def test_judge_cache(server, tmp_path):
    s = server([GOOD])
    cache = tmp_path / "judge_cache.jsonl"
    j = J.Judge("jm", s.url, cache_path=cache)
    a = j.grade(ITEM, "floating")
    b = j.grade(ITEM, "floating")
    assert not a["cached"] and b["cached"] and len(s.requests) == 1
    j2 = J.Judge("jm", s.url, cache_path=cache)          # survives a restart
    assert j2.grade(ITEM, "floating")["cached"] and len(s.requests) == 1
    j3 = J.Judge("other-judge", s.url, cache_path=cache)  # keyed by judge model
    assert not j3.grade(ITEM, "floating")["cached"]


# ---------------------------------------------------------------- self-judging

@pytest.mark.parametrize("a,b,same", [
    ("ukisai/Swift-1.5-Ornith-9B", "ornith9b-nvfp4-qlora.low.mtp0.tools", True),
    ("ukisai/Swift-1.5-Qwen3.8-27b", "swift27b-bf16-base.high.mtp2", True),
    ("/scratch/rowdy/gopal21/gb10_sweep/ckpts/swift27b-nvfp4-base-ukisai", "swift27b", True),
    ("/home/u/.cache/huggingface/hub/models--ukisai--Swift-1.5-Ornith-9B/snapshots/abc",
     "ornith9b", True),
    ("Swift-1.5-Ornith-9B-AWQ", "ornith9b-bf16-base", True),
    ("nvidia/Qwen3.6-35B-A3B-NVFP4", "q36a3b-nvfp4-base.off.mtp0", True),
    ("mymodel-bf16-base", "mymodel-nvfp4-qlora.low.mtp1", True),
    ("Qwen/Qwen3-235B-A22B-Instruct", "swift27b-bf16-base.high.mtp2", False),
    ("ukisai/Swift-1.5-Qwen3.8-27b", "ornith9b-bf16-base.high.mtp0", False),
])
def test_canonical_model(a, b, same):
    assert (J.canonical_model(a) == J.canonical_model(b)) is same


def test_assert_not_under_test():
    J.assert_not_under_test(["big-judge"], {"ornith9b-bf16-base.high.mtp0"})
    with pytest.raises(J.SelfJudgeError):
        J.assert_not_under_test(["ukisai/Swift-1.5-Ornith-9B"], {"ornith9b-bf16-base.high.mtp0"})


def test_probe_reads_served_root(server):
    root = "/scratch/rowdy/gopal21/gb10_sweep/ckpts/swift27b-nvfp4-base"
    s = server([], models=[{"id": "judge", "root": root}])
    j = J.Judge("judge", s.url)
    assert j.probe() == root and j.identities() == ["judge", root]
    with pytest.raises(J.SelfJudgeError):   # served under an alias, still the 27B
        J.assert_not_under_test(j.identities(), {"swift27b-bf16-base.high.mtp2"})


# ---------------------------------------------------------------- CLI with the judge on

def _run(tmp_path, config_id, records, end=True):
    eval_file = tmp_path / "eval.jsonl"
    if not eval_file.exists():
        num = {"id": "n1", "category": "numeric", "messages": [{"role": "user", "content": "tau?"}],
               "grading": {"type": "numeric", "value": 0.047, "unit": "s", "rel_tol": 0.02}}
        eval_file.write_text(json.dumps(num) + "\n" + json.dumps(ITEM) + "\n")
    rd = tmp_path / "results/runs" / config_id / "eval-20261015T000000"
    rd.mkdir(parents=True)
    meta = {"config_id": config_id, "eval_file": str(eval_file), "start": "x"}
    if end:
        meta["end"] = "y"
    (rd / "run_meta.json").write_text(json.dumps(meta))
    (rd / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    return rd


RECS = [{"question_id": "n1", "answer_text": "τ = 47 ms"},
        {"question_id": "j1", "answer_text": "It floats; add a pull-up."}]


def test_cli_with_judge(server, tmp_path, capsys):
    s = server([GOOD], models=[{"id": "big-judge", "root": "Org/Big-Judge-70B"}])
    rd = _run(tmp_path, "ornith9b-bf16-base.high.mtp0", RECS)
    rc = G.main([str(rd), "--judge", "big-judge", "--judge-url", s.url])
    assert rc == 0
    rows = [json.loads(ln) for ln in (rd / "grades.jsonl").read_text().splitlines()]
    assert [(r["question_id"], r["method"], r["score"]) for r in rows] == \
        [("n1", "numeric", 1.0), ("j1", "judge", 1.0)]
    meta = json.loads((rd / "grades_meta.json").read_text())
    assert meta["judge"] == "big-judge" and meta["judge_served_root"] == "Org/Big-Judge-70B"
    assert meta["rules_version"] == G.RULES_VERSION and meta["n_graded"] == 2
    assert (tmp_path / "results/runs/judge_cache.jsonl").exists()


def test_cli_refuses_self_judging(server, tmp_path, capsys):
    s = server([GOOD], models=[{"id": "judge", "root": "ukisai/Swift-1.5-Ornith-9B"}])
    rd = _run(tmp_path, "ornith9b-nvfp4-qlora.low.mtp1", RECS)
    assert G.main([str(rd), "--judge", "judge", "--judge-url", s.url]) == 2
    assert "REFUSED" in capsys.readouterr().err and not (rd / "grades.jsonl").exists()
    assert s.requests == []


def test_cli_refuses_judge_that_is_under_test_elsewhere_in_the_sweep(server, tmp_path, capsys):
    s = server([GOOD])
    _run(tmp_path, "swift27b-bf16-base.high.mtp2", RECS)
    rd = _run(tmp_path, "ornith9b-bf16-base.high.mtp0", RECS)
    assert G.main([str(rd), "--judge", "ukisai/Swift-1.5-Qwen3.8-27b", "--judge-url", s.url]) == 2
    assert not (rd / "grades.jsonl").exists()


def test_cli_judge_only_after_the_run(server, tmp_path, capsys):
    s = server([GOOD])
    rd = _run(tmp_path, "ornith9b-bf16-base.high.mtp0", RECS, end=False)
    assert G.main([str(rd), "--judge", "big-judge", "--judge-url", s.url]) == 2
    assert "not finished" in capsys.readouterr().err and s.requests == []


def test_cli_judge_flags_go_together(tmp_path):
    with pytest.raises(SystemExit):
        G.main([str(tmp_path), "--judge", "x"])


@pytest.mark.parametrize('verdict,score', [('correct', .9), ('incorrect', .1), ('partially_correct', 0), ('partially_correct', 1)])
def test_verdict_scores_follow_fixed_rubric(verdict, score):
    with pytest.raises(ValueError):
        J.parse_verdict(json.dumps({'verdict': verdict, 'score': score}))


def test_judge_extras_cannot_change_identity_or_prompt(monkeypatch):
    judge = J.Judge('independent-judge', 'http://unused', extra_body={
        'model': 'ornith9b', 'messages': [], 'seed': 99, 'stream': True, 'top_k': 1})
    bodies = []
    def http(method, path, body):
        bodies.append(body)
        return {'choices': [{'message': {'content': GOOD}}]}
    monkeypatch.setattr(judge, '_http', http)
    judge.grade(ITEM, 'floating')
    body = bodies[0]
    assert body['model'] == 'independent-judge'
    assert body['messages'] and body['seed'] == 0 and body['stream'] is False
    assert body['top_k'] == 1


def test_cache_does_not_cross_judge_servers(tmp_path, monkeypatch):
    cache = tmp_path / 'judge-cache.jsonl'
    first = J.Judge('judge', 'http://judge-a/v1', cache_path=cache)
    second = J.Judge('judge', 'http://judge-b/v1', cache_path=cache)
    monkeypatch.setattr(first, '_chat', lambda messages: GOOD)
    assert first.grade(ITEM, 'same answer')['score'] == 1
    # Reload the first server's persistent entries, then use a different server.
    second = J.Judge('judge', 'http://judge-b/v1', cache_path=cache)
    monkeypatch.setattr(second, '_chat', lambda messages: BAD_)
    assert second.grade(ITEM, 'same answer')['score'] == 0
