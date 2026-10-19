"""Card-sampling confirmations inherit a matching greedy decoding qualification."""
import hashlib
import json

import pytest

from sweep import frontier
from sweep.grade import grade_run
from sweep.summarize_run import summarize

KEY = "ornith9b-bf16-base"
CID0 = KEY + ".low.mtp0"
CID1 = KEY + ".low.mtp1"


def write_json(path, data):
    path.write_text(json.dumps(data))


def update_meta(run, **data):
    path = run / "run_meta.json"
    write_json(path, {**json.loads(path.read_text()), **data})


def write_records(run, rows):
    (run / "records.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def make_run(root, eval_file, depth, *, sampling="greedy", kind="mtpcheck", stamp="1"):
    cid = CID1 if depth else CID0
    run = root / "runs" / cid / f"{kind}-{stamp}"
    run.mkdir(parents=True)
    seeds = [0, 1, 2] if sampling == "card" else [0]
    flags = ["/immutable/ornith-bf16", "--served-model-name", KEY,
             "--host", "127.0.0.1", "--port", str(20000 + depth + int(stamp)),
             "--no-enable-prefix-caching", "--max-model-len", "16384", "--dtype", "bfloat16"]
    if depth:
        flags += ["--speculative-config", '{"method":"mtp","num_speculative_tokens":1}']
    meta = {"config_id": cid, "ckpt_key": KEY, "model": "ornith9b", "fmt": "bf16", "train": "base",
            "level": "low", "k": depth, "kind": kind, "option": None, "complete": True,
            "end_utc": "2026-10-18T00:01:00+00:00", "sampling": sampling,
            "sampling_params": {"temperature": 1.0 if sampling == "card" else 0.0},
            "n_samples": 1, "seeds": seeds, "concurrency": 8,
            "eval_file": str(eval_file), "eval_sha256": hashlib.sha256(eval_file.read_bytes()).hexdigest(),
            "checkpoint_path": "/immutable/ornith-bf16", "served_flags": flags, "vllm_version": "0.30.0",
            "request_extras": {"thinking_token_budget": 32, "chat_template_kwargs": {"enable_thinking": True}},
            "budget_tokens": 32, "cap_tokens": 4096, "max_model_len": 16384,
            "answer_max_tokens": 2048, "limit_tokens_sent": 32, "context_tokens": 0,
            "n_questions": 3, "n_requests": 3 * len(seeds), "n_done": 3 * len(seeds), "n_errors": 0}
    write_json(run / "run_meta.json", meta)
    rows = []
    for seed in seeds:
        for i in range(3):
            answer = "Final answer: 1 V" if sampling == "greedy" else (
                f"Sample {seed}, draft depth {depth}. Final answer: 1000 mV")
            rows.append({"question_id": f"q{i}", "seed": seed, "answer_text": answer,
                         "reasoning_text": "", "error": "", "finish_reason": "stop",
                         "total_s": 3.0 if depth else 5.0, "ttft_s": 0.1, "ttfa_s": 0.2,
                         "reasoning_tokens": 20, "answer_tokens": 12, "tool_calls": []})
    write_records(run, rows)
    grade_run(run)
    summarize(run, do_grade=False)
    return run


def fixtures(root, proof_kind="mtpcheck"):
    eval_file = root / "eval.jsonl"
    items = [{"id": f"q{i}", "category": "measurement", "messages": [{"role": "user", "content":
        f"Check measurement {i}: 1 mA through 1 kohm. What is the voltage?"}],
        "grading": {"type": "numeric", "value": 1, "unit": "V", "rel_tol": 0.01}} for i in range(3)]
    eval_file.write_text("".join(json.dumps(row) + "\n" for row in items))
    greedy0 = make_run(root, eval_file, 0, kind=proof_kind)
    greedy1 = make_run(root, eval_file, 1, kind=proof_kind)
    card0 = make_run(root, eval_file, 0, sampling="card", kind="eval", stamp="2")
    card1 = make_run(root, eval_file, 1, sampling="card", kind="eval", stamp="2")
    return greedy0, greedy1, card0, card1


@pytest.mark.parametrize("proof_kind", ["mtpcheck", "eval"])
def test_three_seed_confirmation_ranks_after_matching_greedy_qualification(tmp_path, proof_kind):
    # Catches accidentally requiring naturally different stochastic samples to match one greedy seed.
    _, _, _, card1 = fixtures(tmp_path, proof_kind)
    result = frontier.analyse(tmp_path, sampling="card", n_boot=100)
    row = result.rows[result.index[CID1]]
    assert row["eval_run"] == card1.name and row["eval_score"] == 1.0 and row["n_questions"] == 3
    assert row["_rankable"] is True and row["layer_latency"] == 1
    assert row["exact_match_vs_mtp0"] == 1.0
    rows = [json.loads(line) for line in (card1 / "records.jsonl").read_text().splitlines()]
    assert len(rows) == 9 and len({row["answer_text"] for row in rows}) == 3


@pytest.mark.parametrize("problem", ["missing_candidate", "missing_reference", "divergence", "incomplete", "error",
                                     "invalid_sampling_metadata", "wrong_depth"])
def test_card_confirmation_without_current_valid_greedy_proof_remains_unranked(tmp_path, problem):
    greedy0, greedy1, _, card1 = fixtures(tmp_path)
    if problem.startswith("missing"):
        target = greedy1 if problem == "missing_candidate" else greedy0
        (target / "run_meta.json").unlink()
    elif problem == "incomplete":
        update_meta(greedy1, complete=False)
    elif problem == "invalid_sampling_metadata":
        update_meta(greedy1, sampling_params=None)
    elif problem == "wrong_depth":
        update_meta(greedy1, k=2)
        for run in (greedy0, greedy1, card1):
            update_meta(run, served_flags=None)
    else:
        rows = [json.loads(line) for line in (greedy1 / "records.jsonl").read_text().splitlines()]
        rows[0].update({"answer_text": "Different answer"} if problem == "divergence" else {"error": "timeout"})
        write_records(greedy1, rows)
        write_json(greedy1 / "mtp_check.json", {"all_match": True, "exact_match_vs_mtp0": 1.0})
    row, _ = frontier.load_config(tmp_path, CID1, sampling="card")
    assert row["eval_score"] == 1.0 and row["_rankable"] is False


@pytest.mark.parametrize("side", ["confirmation", "greedy_reference", "greedy_candidate"])
@pytest.mark.parametrize("field,value", [
    ("cap_tokens", 8192), ("budget_tokens", 64), ("max_model_len", 8192),
    ("answer_max_tokens", 1024), ("context_tokens", 8192),
    ("eval_sha256", "a" * 64), ("checkpoint_path", "/immutable/different-weights"),
    ("request_extras", {"thinking_token_budget": 64, "chat_template_kwargs": {"enable_thinking": True}}),
    ("vllm_version", "different-runtime"),
])
def test_confirmation_cannot_inherit_proof_for_changed_decoding_settings(tmp_path, side, field, value):
    # A copied success summary must not bless a different checkpoint or reasoning workload.
    greedy0, greedy1, _, card1 = fixtures(tmp_path)
    target = {"confirmation": card1, "greedy_reference": greedy0, "greedy_candidate": greedy1}[side]
    update_meta(target, **{field: value})
    row, _ = frontier.load_config(tmp_path, CID1, sampling="card")
    assert row["_rankable"] is False


@pytest.mark.parametrize("side", ["confirmation", "greedy_reference", "greedy_candidate"])
def test_changed_dtype_flag_cannot_reuse_greedy_qualification(tmp_path, side):
    greedy0, greedy1, _, card1 = fixtures(tmp_path)
    target = {"confirmation": card1, "greedy_reference": greedy0, "greedy_candidate": greedy1}[side]
    meta = json.loads((target / "run_meta.json").read_text())
    flags = meta["served_flags"]
    flags[flags.index("--dtype") + 1] = "float16"
    update_meta(target, served_flags=flags)
    assert frontier.load_config(tmp_path, CID1, sampling="card")[0]["_rankable"] is False


def test_greedy_eval_still_requires_its_own_question_by_question_match(tmp_path):
    _, _, _, card1 = fixtures(tmp_path)
    update_meta(card1, sampling="greedy", sampling_params={"temperature": 0.0})
    # Nine stochastic records cannot validate a one-seed greedy decode, even if an earlier proof passed.
    row, _ = frontier.load_config(tmp_path, CID1, sampling="greedy")
    assert row["_rankable"] is False


def test_card_summary_without_run_identity_cannot_bypass_qualification(tmp_path):
    _, _, _, card1 = fixtures(tmp_path)
    (card1 / "run_meta.json").unlink()
    row, _ = frontier.load_config(tmp_path, CID1, sampling="card")
    assert row["eval_score"] == 1.0 and row["_rankable"] is False
