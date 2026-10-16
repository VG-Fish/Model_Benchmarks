import json

from sweep import mtp_check
from sweep.summarize_run import pct, summarize


def make_run(root, cid, kind, stamp, answers, totals, k, accept=None, errors=()):
    d = root / "runs" / cid / f"{kind}-{stamp}"
    d.mkdir(parents=True)
    level = cid.split(".")[1]
    meta = {"config_id": cid, "ckpt_key": cid.split(".")[0], "model": "ornith9b", "level": level, "k": k,
            "option": None, "kind": kind, "sampling": "greedy", "complete": True,
            "mtp_mean_accept_len": accept, "serving_mem_gib": 30.0}
    (d / "run_meta.json").write_text(json.dumps(meta))
    with (d / "records.jsonl").open("w") as f:
        for i, (a, t) in enumerate(zip(answers, totals)):
            f.write(json.dumps({"question_id": f"q{i}", "seed": 0, "answer_text": a, "reasoning_text": "r",
                                "total_s": t, "ttft_s": 0.1, "ttfa_s": 0.5, "reasoning_tokens": 100,
                                "answer_tokens": 50, "hit_cap": False, "hit_budget": False,
                                "finish_reason": "stop", "tool_calls": [], "tool_time_s": 0.0,
                                "error": "boom" if i in errors else ""}) + "\n")
    return d


ANS = ["alpha", "beta", "gamma", "delta"]


def test_compare_counts_exact_matches(tmp_path):
    r0 = make_run(tmp_path, "ornith9b-bf16-base.low.mtp0", "mtpcheck", "20260101T000000", ANS, [1, 2, 3, 4], 0)
    r1 = make_run(tmp_path, "ornith9b-bf16-base.low.mtp1", "mtpcheck", "20260101T010000",
                  ["alpha", "betA", "gamma", "delta"], [1, 1, 1, 1], 1, accept=1.8)
    c = mtp_check.compare(r1, r0)
    assert c["n_compared"] == 4 and c["n_matching"] == 3 and c["exact_match_vs_mtp0"] == 0.75
    assert not c["all_match"]
    q1 = next(q for q in c["questions"] if q["question_id"] == "q1")
    assert q1["first_diff_char"] == 3 and q1["agree_prefix_frac"] == 0.75


def test_errors_are_not_compared(tmp_path):
    r0 = make_run(tmp_path, "ornith9b-bf16-base.low.mtp0", "mtpcheck", "20260101T000000", ANS, [1] * 4, 0)
    r1 = make_run(tmp_path, "ornith9b-bf16-base.low.mtp1", "mtpcheck", "20260101T010000", ANS, [1] * 4, 1,
                  errors=(2,))
    c = mtp_check.compare(r1, r0)
    assert c["n_compared"] == 3 and c["exact_match_vs_mtp0"] == 1.0 and c["n_errors"] == 1
    assert not c["all_match"]


def test_check_run_finds_reference_and_updates_summary(tmp_path):
    make_run(tmp_path, "ornith9b-bf16-base.high.mtp0", "mtpcheck", "20260101T000000", ANS, [1] * 4, 0)
    newer0 = make_run(tmp_path, "ornith9b-bf16-base.high.mtp0", "mtpcheck", "20260102T000000", ANS, [1] * 4, 0)
    r2 = make_run(tmp_path, "ornith9b-bf16-base.high.mtp2", "mtpcheck", "20260103T000000", ANS, [1] * 4, 2, 2.1)
    res = mtp_check.check_run(r2, results_root=tmp_path)
    assert res["ref_run"].endswith(newer0.name)
    s = json.loads((r2 / "summary.json").read_text())
    assert s["exact_match_vs_mtp0"] == 1.0 and s["mtp_mean_accept_len"] == 2.1


def test_best_depth_picks_fastest_matching_depth(tmp_path):
    cid = "ornith9b-bf16-base.medium.mtp{}"
    make_run(tmp_path, cid.format(0), "mtpcheck", "20260101T000000", ANS, [10, 10, 10, 10], 0)
    make_run(tmp_path, cid.format(1), "mtpcheck", "20260101T010000", ANS, [7, 7, 7, 7], 1, 1.8)
    make_run(tmp_path, cid.format(2), "mtpcheck", "20260101T020000", ["x"] + ANS[1:], [5, 5, 5, 5], 2, 2.2)
    b = mtp_check.best_depth("ornith9b-bf16-base", "medium", results_root=tmp_path)
    assert b["best_k"] == 1
    assert b["depths"]["2"]["exact_match_vs_mtp0"] == 0.75 and not b["depths"]["2"]["eligible"]
    assert mtp_check.best_depth("ornith9b-bf16-base", "medium", min_match=0.7, results_root=tmp_path)["best_k"] == 1
    allb = mtp_check.best_all(results_root=tmp_path)
    assert allb["ornith9b-bf16-base"]["medium"]["best_k"] == 1


def test_mtp0_alone_is_best_when_nothing_else_matches(tmp_path):
    cid = "ornith9b-bf16-base.off.mtp{}"
    make_run(tmp_path, cid.format(0), "mtpcheck", "20260101T000000", ANS, [10] * 4, 0)
    make_run(tmp_path, cid.format(3), "mtpcheck", "20260101T010000", ["z"] * 4, [1] * 4, 3, 2.5)
    assert mtp_check.best_depth("ornith9b-bf16-base", "off", results_root=tmp_path)["best_k"] == 0


def test_summary_fields(tmp_path):
    d = make_run(tmp_path, "ornith9b-bf16-base.low.mtp0", "eval", "20260101T000000", ANS, [1, 2, 3, 4], 0)
    (d / "grades.jsonl").write_text("\n".join(json.dumps({"question_id": f"q{i}", "score": s, "method": "exact"})
                                              for i, s in enumerate([1, 0, 1])))
    s = summarize(d, do_grade=False)
    assert s["n"] == 4 and s["eval_score"] == 0.5          # ungraded q3 counts as 0
    assert s["p90_total_s"] == pct([1, 2, 3, 4], 90) == 3.7
    assert s["exact_match_vs_mtp0"] == 1.0 and s["serving_mem_gib"] == 30.0
    for key in ("p50_ttft_s", "p90_ttfa_s", "think_mean", "think_p90", "cap_hit_rate",
                "tool_calls_per_q", "tool_time_s_mean", "mtp_mean_accept_len"):
        assert key in s


def test_scoring_rule():
    from sweep.summarize_run import score_records
    recs = [{"question_id": q, "seed": s} for q in ("a", "b", "c", "d") for s in (0, 1)]
    grades = [{"question_id": "a", "seed": 0, "score": 1}, {"question_id": "a", "seed": 1, "score": 0},
              {"question_id": "b", "seed": 0, "score": None}, {"question_id": "b", "seed": 1, "score": None},
              {"question_id": "c", "seed": 0, "score": "oops"}, {"question_id": "c", "seed": 1, "score": 1}]
    # a: (1+0)/2 = .5; b: ungraded, left out; c: (0+1)/2 = .5; d: no grades -> 0
    score, n = score_records(recs, grades)
    assert abs(score - (0.5 + 0.5 + 0.0) / 3) < 1e-9 and n == 6


def update_meta(run, **values):
    p = run / 'run_meta.json'
    p.write_text(json.dumps({**json.loads(p.read_text()), **values}))


def test_candidate_missing_reference_questions_does_not_pass(tmp_path):
    r0 = make_run(tmp_path, 'ornith9b-bf16-base.low.mtp0', 'mtpcheck', '1', ANS, [10] * 4, 0)
    r1 = make_run(tmp_path, 'ornith9b-bf16-base.low.mtp1', 'mtpcheck', '2', ANS[:2], [1] * 2, 1)
    assert not mtp_check.compare(r1, r0)['all_match']
    assert mtp_check.best_depth('ornith9b-bf16-base', 'low', results_root=tmp_path)['best_k'] == 0


def test_best_depth_rejects_errors_even_with_perfect_successful_agreement(tmp_path):
    make_run(tmp_path, 'ornith9b-bf16-base.low.mtp0', 'mtpcheck', '1', ANS, [10] * 4, 0)
    make_run(tmp_path, 'ornith9b-bf16-base.low.mtp1', 'mtpcheck', '2', ANS, [1] * 4, 1, errors=(2,))
    assert mtp_check.best_depth('ornith9b-bf16-base', 'low', results_root=tmp_path)['best_k'] == 0


def test_best_depth_uses_complete_runs_at_reference_load(tmp_path):
    cid = 'ornith9b-bf16-base.low.mtp{}'
    r0 = make_run(tmp_path, cid.format(0), 'mtpcheck', '1', ANS, [10] * 4, 0)
    bad = make_run(tmp_path, cid.format(0), 'mtpcheck', '3', ANS, [0.1] * 4, 0)
    update_meta(bad, complete=False)
    r1 = make_run(tmp_path, cid.format(1), 'mtpcheck', '2', ANS, [1] * 4, 1)
    update_meta(r0, concurrency=8)
    update_meta(r1, concurrency=1)
    assert mtp_check.latest_run(cid.format(0), results_root=tmp_path) == r0
    assert mtp_check.best_depth('ornith9b-bf16-base', 'low', results_root=tmp_path)['best_k'] == 0


def test_compare_rejects_different_load_or_eval_identity(tmp_path):
    r0 = make_run(tmp_path, 'ornith9b-bf16-base.low.mtp0', 'mtpcheck', '1', ANS, [10] * 4, 0)
    r1 = make_run(tmp_path, 'ornith9b-bf16-base.low.mtp1', 'mtpcheck', '2', ANS, [1] * 4, 1)
    update_meta(r0, concurrency=8, eval_sha256='dataset-a')
    update_meta(r1, concurrency=1, eval_sha256='dataset-b')
    result = mtp_check.compare(r1, r0)
    assert not result['all_match']
    assert result['incompatibilities']


def test_best_depth_does_not_use_stale_saved_check(tmp_path):
    make_run(tmp_path, 'ornith9b-bf16-base.low.mtp0', 'mtpcheck', '1', ANS, [10] * 4, 0)
    r1 = make_run(tmp_path, 'ornith9b-bf16-base.low.mtp1', 'mtpcheck', '2', ['wrong'] * 4, [1] * 4, 1)
    (r1 / 'mtp_check.json').write_text(json.dumps({'exact_match_vs_mtp0': 1.0, 'all_match': True}))
    assert mtp_check.best_depth('ornith9b-bf16-base', 'low', results_root=tmp_path)['best_k'] == 0


def test_full_eval_uses_full_eval_reference_ahead_of_short_check(tmp_path):
    cid = 'ornith9b-bf16-base.low.mtp{}'
    make_run(tmp_path, cid.format(0), 'mtpcheck', '1', ANS[:2], [10] * 2, 0)
    full = make_run(tmp_path, cid.format(0), 'eval', '2', ANS, [10] * 4, 0)
    r1 = make_run(tmp_path, cid.format(1), 'eval', '3', ANS, [1] * 4, 1)
    result = mtp_check.check_run(r1, results_root=tmp_path)
    assert result['ref_run'].endswith(full.name)
    assert result['all_match']


def rewrite_records(run, transform):
    p = run / 'records.jsonl'
    rows = [json.loads(line) for line in p.read_text().splitlines()]
    p.write_text(''.join(json.dumps(transform(row)) + '\n' for row in rows))


def test_truncated_matching_answers_are_ineligible(tmp_path):
    cid = 'ornith9b-bf16-base.low.mtp{}'
    r0 = make_run(tmp_path, cid.format(0), 'mtpcheck', '1', ANS, [10] * 4, 0)
    r1 = make_run(tmp_path, cid.format(1), 'mtpcheck', '2', ANS, [1] * 4, 1)
    rewrite_records(r1, lambda row: {**row, 'finish_reason': 'length'})
    assert not mtp_check.compare(r1, r0)['all_match']
    assert mtp_check.best_depth('ornith9b-bf16-base', 'low', results_root=tmp_path)['best_k'] == 0
    rewrite_records(r0, lambda row: {**row, 'finish_reason': 'length'})
    assert mtp_check.best_depth('ornith9b-bf16-base', 'low', results_root=tmp_path)['best_k'] is None


def test_empty_matching_answers_do_not_pass_the_decoding_gate(tmp_path):
    cid = 'ornith9b-bf16-base.low.mtp{}'
    r0 = make_run(tmp_path, cid.format(0), 'mtpcheck', '1', [' '] * 4, [10] * 4, 0)
    r1 = make_run(tmp_path, cid.format(1), 'mtpcheck', '2', [' '] * 4, [1] * 4, 1)
    assert not mtp_check.compare(r1, r0)['all_match']
    assert mtp_check.best_depth('ornith9b-bf16-base', 'low', results_root=tmp_path)['best_k'] is None


def test_current_stream_without_terminal_finish_is_rejected(tmp_path):
    cid = 'ornith9b-bf16-base.low.mtp{}'
    r0 = make_run(tmp_path, cid.format(0), 'mtpcheck', '1', ANS, [10] * 4, 0)
    r1 = make_run(tmp_path, cid.format(1), 'mtpcheck', '2', ANS, [1] * 4, 1)
    rewrite_records(r1, lambda row: {key: value for key, value in row.items() if key != 'finish_reason'})
    assert not mtp_check.compare(r1, r0)['all_match']
