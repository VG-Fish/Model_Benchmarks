"""run_eval end to end against tests/mock_vllm.py (needs the openai package; skipped without it)."""
import asyncio
import json

import pytest

pytest.importorskip("openai")

from sweep import mtp_check, run_eval  # noqa: E402
import mock_vllm  # noqa: E402  (sweep/tests is on sys.path under pytest)


@pytest.fixture()
def server():
    srv, st, url = mock_vllm.start()
    yield st, url
    srv.shutdown()


def run(url, tmp_path, *extra):
    argv = ["--base-url", url, "--ckpt", "ornith9b-bf16-base", "--k", "1", "--results-root", str(tmp_path),
            "--budgets", str(tmp_path / "budgets.json"), "--concurrency", "3", "--no-grade", *extra]
    return asyncio.run(run_eval.amain(run_eval.parse_args(argv)))


def test_pilot_then_all_levels(server, tmp_path):
    st, url = server
    assert run(url, tmp_path, "--kinds", "pilot,mtpcheck", "--limit", "6") == 0
    budgets = json.loads((tmp_path / "budgets.json").read_text())["ornith9b"]
    assert budgets["p25"] == 40 and budgets["median"] == 40 and budgets["n"] == 6
    runs = sorted((tmp_path / "runs").glob("*/*/run_meta.json"))
    kinds = sorted((p.parent.parent.name, p.parent.name.split("-")[0]) for p in runs)
    assert kinds == [("ornith9b-bf16-base.high.mtp1", "mtpcheck"), ("ornith9b-bf16-base.high.mtp1", "pilot"),
                     ("ornith9b-bf16-base.low.mtp1", "mtpcheck"), ("ornith9b-bf16-base.medium.mtp1", "mtpcheck"),
                     ("ornith9b-bf16-base.off.mtp1", "mtpcheck")]
    low = next(p.parent for p in runs if ".low." in str(p))
    recs = [json.loads(x) for x in (low / "records.jsonl").read_text().splitlines()]
    assert len(recs) == 6 and all(not r["error"] for r in recs)
    r = recs[0]
    assert r["mechanism"] == "budget" and r["budget_tokens"] == 40 and r["cap_tokens"] == 4096
    assert r["reasoning_tokens"] == 40 and r["answer_tokens"] == 6 and r["hit_budget"] and not r["hit_cap"]
    assert r["ttft_s"] <= r["ttfa_s"] <= r["total_s"] and r["answer_text"].startswith("w0 w1")
    assert r["reasoning_text"] == "t" * 40
    meta = json.loads((low / "run_meta.json").read_text())
    assert meta["complete"] and meta["mtp_mean_accept_len"] == 1.8 and meta["warmup"]["n"] == 3
    summ = json.loads((low / "summary.json").read_text())
    assert summ["n"] == 6 and summ["budget_hit_rate"] == 1.0 and summ["p90_total_s"] is not None
    off = [json.loads(x) for x in (next(p.parent for p in runs if ".off." in str(p)) / "records.jsonl").read_text().splitlines()]
    assert all(x["reasoning_tokens"] == 0 and x["mechanism"] == "off" for x in off)
    # warm-up questions never reach records, and the eval questions are the first 6 of the file
    ids = {x["question_id"] for x in recs}
    assert not any(i.startswith("warmup") for i in ids) and len(ids) == 6
    # request bodies: off sends enable_thinking false, low sends the pilot budget
    sent = [b for b in st.bodies if b.get("thinking_token_budget") == 40]
    assert sent and all(b["temperature"] == 0.0 for b in sent)


def test_mtp_check_on_two_identical_mock_runs(server, tmp_path):
    st, url = server
    assert run(url, tmp_path, "--kinds", "smoke", "--levels", "off", "--limit", "4", "--k", "0") == 0
    assert run(url, tmp_path, "--kinds", "smoke", "--levels", "off", "--limit", "4") == 0
    r1 = next((tmp_path / "runs" / "ornith9b-bf16-base.off.mtp1").glob("smoke-*"))
    r0 = next((tmp_path / "runs" / "ornith9b-bf16-base.off.mtp0").glob("smoke-*"))
    res = mtp_check.check_run(r1, ref=r0)
    assert res["exact_match_vs_mtp0"] == 1.0 and res["all_match"]


@pytest.mark.parametrize("level,want", [("off", 2048), ("high", 6144)])
def test_answer_limit_only_adds_thinking_room_when_enabled(server, tmp_path, level, want):
    st, url = server
    assert run(url, tmp_path, "--kinds", "smoke", "--levels", level, "--limit", "1", "--k", "0") == 0
    rd = next((tmp_path / "runs" / f"ornith9b-bf16-base.{level}.mtp0").glob("smoke-*"))
    records = [json.loads(line) for line in (rd / "records.jsonl").read_text().splitlines()]
    assert records[0]["max_tokens"] == want
    assert st.bodies[-1]["max_tokens"] == want


def test_card_sampling_seeds(server, tmp_path):
    st, url = server
    assert run(url, tmp_path, "--kinds", "smoke", "--levels", "off", "--limit", "2",
               "--sampling", "card", "--seeds", "2") == 0
    d = next((tmp_path / "runs" / "ornith9b-bf16-base.off.mtp1").glob("smoke-*"))
    recs = [json.loads(x) for x in (d / "records.jsonl").read_text().splitlines()]
    assert sorted((r["question_id"], r["seed"]) for r in recs) == sorted(
        (q, s) for q in {r["question_id"] for r in recs} for s in (0, 1))
    assert all(r["temperature"] == 1.0 for r in recs)
    assert json.loads((d / "run_meta.json").read_text())["sampling"] == "card"
    assert any(b.get("top_k") == 20 for b in st.bodies)


def test_bo3_stream_returns_all_samples_and_combined_usage(server):
    from sweep.client import make_client, stream_chat
    _, url = server
    async def request():
        async with make_client(url) as client:
            return await stream_chat(client, 'ornith9b-bf16-base',
                [{'role': 'user', 'content': 'q'}], max_tokens=100, n=3)
    result = asyncio.run(request())
    assert not result['error']
    assert len(result['samples']) == 3 and all(s['answer_text'] for s in result['samples'])
    assert result['completion_tokens'] == 138
    assert result['reasoning_tokens'] == 120
    assert result['answer_tokens'] == 18
