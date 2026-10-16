"""Tests for sweep/frontier.py: tie bands, paired bootstrap, dominance, layers, deployed pick,
and an end-to-end run on the synthetic results tree (sweep/tests/synth_results.py)."""

from __future__ import annotations

import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sweep import frontier as fx  # noqa: E402
from sweep.tests import synth_results as synth  # noqa: E402

LAT, CAP, MEM = fx.FRONTIERS["latency"], fx.FRONTIERS["capacity"], fx.FRONTIERS["memory"]


# --------------------------------------------------------------------------- helpers

def comparer(*vectors, n_boot=2000, seed=1):
    scores = [None if v is None else {f"q{i}": float(s) for i, s in enumerate(v)} for v in vectors]
    point = [None if v is None else float(np.mean(v)) for v in vectors]
    n = [None if v is None else len(v) for v in vectors]
    return fx.AccuracyComparer(scores, point, n, n_boot=n_boot, seed=seed)


def binary(p, n=200, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.random(n) < p).astype(float)


# --------------------------------------------------------------------------- parsing

def test_parse_config_id():
    p = fx.parse_config_id("ornith9b-nvfp4-qlora.low.mtp0.tools")
    assert (p["model"], p["fmt"], p["train"], p["level"], p["mtp_k"], p["option"]) == \
        ("ornith9b", "nvfp4", "qlora", "low", 0, "tools")
    p = fx.parse_config_id("swift27b-nvfp4-base-ukisai.high.mtp2")
    assert p["ckpt_key"] == "swift27b-nvfp4-base-ukisai" and p["train"] == "base" and p["option"] is None
    p = fx.parse_config_id("weird")
    assert p["model"] == "weird" and p["level"] is None and p["mtp_k"] is None


# --------------------------------------------------------------------------- tie bands

@pytest.mark.parametrize("a,b,fr,expected", [
    (100.0, 104.9, LAT, 0),      # under 5%: tie
    (100.0, 105.1, LAT, 1),      # lower latency wins
    (10.0, 11.0, CAP, 0),        # within 10% (inclusive): tie
    (10.0, 12.0, CAP, -1),       # 12 students beat 10
    (0.0, 0.0, CAP, 0),
    (0.0, 1.0, CAP, -1),
    (20.0, 20.9, MEM, 0),
    (20.0, 21.2, MEM, 1),
])
def test_x_compare_bands(a, b, fr, expected):
    xc = fx.x_compare(np.array([a, b]), fr)
    assert xc[0, 1] == expected
    assert xc[1, 0] == -expected


def test_x_compare_missing_is_neutral():
    xc = fx.x_compare(np.array([1.0, np.nan, 3.0]), LAT)
    assert (xc[1] == 0).all() and (xc[:, 1] == 0).all()
    assert xc[0, 2] == 1


# --------------------------------------------------------------------------- bootstrap

def test_identical_scores_tie():
    v = binary(0.6)
    acc = comparer(v, v.copy())
    assert acc.result(0, 1) == 0 and acc.result(1, 0) == 0


def test_clear_difference_is_strict_and_antisymmetric():
    good, bad = binary(0.85, seed=1), binary(0.45, seed=2)
    acc = comparer(good, bad)
    assert acc.result(0, 1) == 1
    assert acc.result(1, 0) == -1


def test_small_paired_difference_is_tie():
    base = binary(0.6, seed=3)
    better = base.copy()
    better[np.flatnonzero(base == 0)[:3]] = 1.0  # 3 more right out of 200
    acc = comparer(better, base)
    assert acc.observed[0, 1] == pytest.approx(3 / 200)
    assert acc.result(0, 1) == 0


def test_pairing_detects_consistent_small_gain():
    # 12 more right, never worse: paired bootstrap calls it, an unpaired test would not.
    base = binary(0.6, seed=4)
    better = base.copy()
    better[np.flatnonzero(base == 0)[:12]] = 1.0
    acc = comparer(better, base)
    assert acc.result(0, 1) == 1
    unpaired = fx.AccuracyComparer([None, None], [better.mean(), base.mean()], [200, 200])
    assert unpaired.result(0, 1) == 0


def test_bootstrap_is_deterministic_and_matches_naive_loop():
    a, b = binary(0.70, seed=5), binary(0.62, seed=6)
    acc = comparer(a, b, n_boot=3000, seed=11)
    w = acc.weights(200)
    assert w.shape == (3000, 200) and np.allclose(w.sum(axis=1), 1.0)
    boot = w @ (a - b)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    naive = 1 if lo > 0 else (-1 if hi < 0 else 0)
    assert acc.result(0, 1) == naive
    assert comparer(a, b, n_boot=3000, seed=11).result(0, 1) == naive


def test_different_question_sets_pair_on_intersection():
    a = binary(0.7, seed=7)
    scores = [{f"q{i}": float(s) for i, s in enumerate(a)},
              {f"q{i}": float(s) for i, s in enumerate(a[:150])}]
    acc = fx.AccuracyComparer(scores, [a.mean(), a[:150].mean()], [200, 150], n_boot=1000)
    assert acc.observed[0, 1] == 0.0  # identical on the 150 shared questions
    assert acc.result(0, 1) == 0


def test_fallback_without_grades():
    acc = fx.AccuracyComparer([None, None, None], [0.9, 0.5, 0.88], [200, 200, None])
    assert acc.result(0, 1) == 1      # normal approximation, clearly different
    assert acc.result(0, 2) == 1      # n unknown: plain comparison
    tie = fx.AccuracyComparer([None, None], [0.60, 0.62], [100, 100])
    assert tie.result(0, 1) == 0


# --------------------------------------------------------------------------- dominance

def dom_for(x, vectors, fr=LAT):
    acc = comparer(*vectors)
    score = np.array([np.mean(v) for v in vectors])
    return fx.dominance_matrix(np.array(x, float), score, fr, acc)


def test_dominance_rules():
    hi, hi2, lo = binary(0.85, seed=1), binary(0.85, seed=1), binary(0.45, seed=2)
    # faster and as accurate -> dominates
    d = dom_for([10.0, 20.0], [hi, hi2])
    assert d[0, 1] and not d[1, 0]
    # latency tie (3%) and accuracy tie -> neither
    d = dom_for([10.0, 10.3], [hi, hi2])
    assert not d.any()
    # latency tie, significantly more accurate -> dominates
    d = dom_for([10.0, 10.3], [lo, hi])
    assert d[1, 0] and not d[0, 1]
    # faster but significantly less accurate -> neither
    d = dom_for([10.0, 20.0], [lo, hi])
    assert not d.any()
    # capacity: more students is better
    d = dom_for([32.0, 8.0], [hi, hi2], CAP)
    assert d[0, 1] and not d[1, 0]


def test_missing_axis_excluded():
    v = binary(0.7)
    d = dom_for([10.0, np.nan, 30.0], [v, v, v])
    assert not d[1].any() and not d[:, 1].any()
    assert d[0, 2]


# --------------------------------------------------------------------------- layers

def test_layers_chain_and_antichain():
    d = np.zeros((4, 4), bool)
    d[0, 1] = d[1, 2] = True  # 0 > 1 > 2; 3 independent
    assert list(fx.pareto_layers(d)) == [1, 2, 3, 1]
    assert list(fx.pareto_layers(np.zeros((3, 3), bool))) == [1, 1, 1]
    assert fx.pareto_layers(np.zeros((0, 0), bool)).shape == (0,)


def test_layers_non_transitive_ladder():
    # a dominates b, b dominates c, but a does not dominate c (tie bands):
    # c still sits below b, so layers are 1, 2, 3.
    d = np.zeros((3, 3), bool)
    d[0, 1] = d[1, 2] = True
    assert list(fx.pareto_layers(d)) == [1, 2, 3]


def test_layers_collapse_cycles():
    d = np.zeros((5, 5), bool)
    d[0, 1] = d[1, 2] = d[2, 0] = True   # cycle 0 > 1 > 2 > 0
    d[2, 3] = True                        # the cycle dominates 3
    d[3, 4] = True
    assert list(fx.pareto_layers(d)) == [1, 1, 1, 2, 3]


def test_layers_independent_of_order():
    rng = np.random.default_rng(3)
    d = np.triu(rng.random((9, 9)) < 0.3, k=1)  # a random DAG
    base = fx.pareto_layers(d)
    for perm in itertools.islice(itertools.permutations(range(9)), 0, 200, 37):
        perm = np.array(perm)
        assert list(fx.pareto_layers(d[np.ix_(perm, perm)])) == list(base[perm])
    for j, i in zip(*np.nonzero(d)):
        assert base[i] > base[j]


# --------------------------------------------------------------------------- deployed

def test_choose_deployed():
    rows = [{"config_id": "a", "eval_score": 0.9, "p90_total_s": 45.0},
            {"config_id": "b", "eval_score": 0.7, "p90_total_s": 20.0},
            {"config_id": "c", "eval_score": 0.8, "p90_total_s": 29.0},
            {"config_id": "d", "eval_score": 0.95, "p90_total_s": 10.0}]
    layers = {0: 1, 1: 1, 2: 1, 3: 2}  # d is not on the frontier
    assert fx.choose_deployed(rows, layers, 30.0) == 2
    assert fx.choose_deployed(rows, layers, 60.0) == 0
    assert fx.choose_deployed(rows, layers, 5.0) is None
    rows[1]["eval_score"] = 0.8  # tie on score -> lower p90 wins
    assert fx.choose_deployed(rows, layers, 30.0) == 1


# --------------------------------------------------------------------------- end to end

@pytest.fixture(scope="module")
def synth_tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("synth") / "results"
    ids = synth.write_synthetic_results(root)
    an = fx.analyse(root)
    return root, ids, an


def by_id(an):
    return {r["config_id"]: r for r in an.rows}


def test_end_to_end_rows_and_csv(synth_tree):
    root, ids, an = synth_tree
    assert sorted(r["config_id"] for r in an.rows) == sorted(ids) and len(ids) == 60
    out = fx.write_csv(an, root / "frontier.csv")
    with out.open() as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == fx.CSV_COLUMNS and len(rows) == 60
    assert sum(r["deployed"] == "1" for r in rows) == 1
    for name in fx.FRONTIERS:
        assert any(r[f"layer_{name}"] == "1" for r in rows)


def test_end_to_end_layers_respect_dominance(synth_tree):
    _, _, an = synth_tree
    for name in fx.FRONTIERS:
        layer = {i: r[f"layer_{name}"] for i, r in enumerate(an.rows)}
        dom = an.dom[name]
        for j, i in zip(*np.nonzero(dom)):
            assert layer[i] > layer[j]
        for i, l in layer.items():
            if l == 1:
                assert not dom[:, i].any()


def test_end_to_end_edge_cases(synth_tree):
    root, _, an = synth_tree
    rows = by_id(an)
    for cid in synth.MTPCHECK_ONLY:  # mtpcheck only: empty eval cells, agreement kept
        r = rows[cid]
        assert r["eval_score"] is None and r["layer_latency"] is None and r["eval_run"] is None
        assert r["exact_match_vs_mtp0"] is not None and r["mechanism"] == "budget"
    r = rows[synth.NO_STRESS]
    assert r["max_students"] is None and r["layer_capacity"] is None and r["layer_latency"]
    r = rows[synth.NO_GRADES]
    assert r["eval_score"] is not None and r["layer_latency"]
    r = rows[synth.NO_SUMMARY]  # metrics recomputed from records.jsonl / run_meta.json
    recs = [json.loads(line) for line in
            (root / "runs" / synth.NO_SUMMARY / r["eval_run"] / "records.jsonl").open()]
    assert r["p90_total_s"] == pytest.approx(np.percentile([x["total_s"] for x in recs], 90))
    assert r["serving_mem_gib"] is not None and r["n_questions"] == 200
    r = rows[synth.MULTI_RUN]  # the real run, not the older all-wrong one or the empty newer one
    assert r["eval_score"] > 0.3
    assert sorted(p.name for p in (root / "runs" / synth.MULTI_RUN).glob("eval-*"))[1] == r["eval_run"]


def test_end_to_end_ties(synth_tree):
    _, _, an = synth_tree
    i, j = an.index[synth.TWIN[0]], an.index[synth.TWIN[1]]
    assert an.acc.result(i, j) == 0                      # 3 questions apart: tie
    assert not an.dom["latency"][i, j] and not an.dom["latency"][j, i]  # 3% apart: tie
    fast, slow = an.index["ornith9b-nvfp4-qlora.low.mtp2"], an.index["ornith9b-nvfp4-qlora.low.mtp0"]
    assert an.acc.observed[fast, slow] == 0              # MTP keeps answers identical
    assert an.dom["latency"][fast, slow]                 # ... and is faster


def test_end_to_end_deployed(synth_tree):
    _, _, an = synth_tree
    dep = an.rows[an.deployed]
    assert dep["layer_latency"] == 1 and dep["p90_total_s"] < 30
    better = [r for r in an.rows if r["layer_latency"] == 1 and r["p90_total_s"] < 30
              and r["eval_score"] > dep["eval_score"]]
    assert not better


def test_question_scores_policy(tmp_path):
    run = tmp_path / "eval-1"
    run.mkdir()
    grades = [{"question_id": "a", "seed": 1, "score": 1.0}, {"question_id": "a", "seed": 2, "score": 0.0},
              {"question_id": "b", "score": 1.0}, {"question_id": "c", "score": None, "method": "ungraded"}]
    (run / "grades.jsonl").write_text("".join(json.dumps(g) + "\n" for g in grades))
    recs = [{"question_id": "a", "seed": 1}, {"question_id": "a", "seed": 2}, {"question_id": "b", "seed": 0},
            {"question_id": "c"}, {"question_id": "d", "error": "timeout"}]
    (run / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    # ungraded (score null) is left out; a record with no grade (d, timed out) counts 0
    assert fx.question_scores(run, n_records=5) == {"a": 0.5, "b": 1.0, "d": 0.0}
    assert fx.question_scores(run / "missing") is None


def test_card_sampling_reruns_do_not_replace_grid_runs(tmp_path):
    root = tmp_path / "runs" / "swift27b-nvfp4-qlora.high.mtp2"
    for stamp, sampling, score in (("20261020T000000", "greedy", 0.8), ("20261025T000000", "card", 0.6)):
        run = root / f"eval-{stamp}"
        run.mkdir(parents=True)
        (run / "summary.json").write_text(json.dumps({"eval_score": score, "sampling": sampling}))
    assert fx.analyse(tmp_path).rows[0]["eval_score"] == 0.8
    assert fx.analyse(tmp_path, sampling="card").rows[0]["eval_score"] == 0.6
    assert fx.analyse(tmp_path, sampling="any").rows[0]["eval_score"] == 0.6
    bo3 = tmp_path / "runs" / "ornith9b-nvfp4-qlora.low.mtp2.bo3" / "eval-20261020T000000"
    bo3.mkdir(parents=True)
    (bo3 / "summary.json").write_text(json.dumps({"eval_score": 0.7, "sampling": "card"}))
    rows = {r["config_id"]: r for r in fx.analyse(tmp_path).rows}
    assert rows["ornith9b-nvfp4-qlora.low.mtp2.bo3"]["eval_score"] == 0.7


def test_cli_and_empty_inputs(tmp_path, capsys):
    assert fx.main(["--results", str(tmp_path / "nothing")]) == 0
    with (tmp_path / "nothing" / "frontier.csv").open() as fh:
        assert fh.read().strip() == ",".join(fx.CSV_COLUMNS)
    assert "deployed" in capsys.readouterr().out


def test_garbage_inputs_do_not_crash(tmp_path):
    run = tmp_path / "runs" / "ornith9b-bf16-base.low.mtp0" / "eval-20261020T000000"
    run.mkdir(parents=True)
    (run / "summary.json").write_text("[1, 2")
    (run / "grades.jsonl").write_text('not json\n{"question_id": "q1", "score": "x"}\n'
                                      '{"question_id": "q2", "score": 1, "method": "ungraded"}\n')
    (run / "records.jsonl").write_text('{"total_s": null}\n[]\n')
    (tmp_path / "stress" / "ornith9b-bf16-base.low.mtp0" / "s1").mkdir(parents=True)
    (tmp_path / "stress" / "ornith9b-bf16-base.low.mtp0" / "s1" / "steps.csv").write_text(
        "students,passed\n1,1\n2,1\n4,0\n")
    an = fx.analyse(tmp_path)
    (r,) = an.rows
    # q1's unparsable score counts 0; q2 keeps its score
    assert r["eval_score"] == 0.5 and r["p90_total_s"] is None and r["max_students"] == 2
    assert r["mechanism"] == "budget" and r["layer_latency"] is None


def make_cohort_run(root, cid, stamp='1', **meta):
    run = root / 'runs' / cid / f'eval-{stamp}'
    run.mkdir(parents=True)
    (run / 'run_meta.json').write_text(json.dumps({'complete': True, 'concurrency': 8,
        'sampling': 'greedy', 'eval_sha256': 'same-eval', **meta}))
    (run / 'summary.json').write_text(json.dumps({'n': 2, 'p90_total_s': 10, 'eval_score': 1}))
    recs = [{'question_id': 'a', 'seed': 0, 'total_s': 10}, {'question_id': 'b', 'seed': 0, 'total_s': 10}]
    (run / 'records.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in recs))
    (run / 'grades.jsonl').write_text(''.join(json.dumps({'question_id': r['question_id'], 'seed': 0,
        'score': 1}) + '\n' for r in recs))
    return run


def test_frontier_skips_incomplete_and_nonreference_load_runs(tmp_path):
    cid = 'ornith9b-bf16-base.low.mtp0'
    good = make_cohort_run(tmp_path, cid)
    make_cohort_run(tmp_path, cid, stamp='2', concurrency=1)
    make_cohort_run(tmp_path, cid, stamp='3', complete=False)
    assert fx.load_config(tmp_path, cid)[0]['eval_run'] == good.name


def test_frontier_refuses_to_merge_different_eval_or_judge_cohorts(tmp_path):
    make_cohort_run(tmp_path, 'ornith9b-bf16-base.low.mtp0')
    run = make_cohort_run(tmp_path, 'swift27b-bf16-base.low.mtp0', eval_sha256='different-eval')
    with pytest.raises(ValueError, match='comparable|cohort|eval'):
        fx.analyse(tmp_path)
    meta = json.loads((run / 'run_meta.json').read_text())
    (run / 'run_meta.json').write_text(json.dumps({**meta, 'eval_sha256': 'same-eval', 'judge': 'judge-b'}))
    with pytest.raises(ValueError, match='comparable|cohort|judge'):
        fx.analyse(tmp_path)


def test_different_question_sets_cannot_dominate_using_shared_subset():
    scores = [{'a': 1, 'b': 0}, {'a': 1}]
    acc = fx.AccuracyComparer(scores, [.5, 1], [2, 1], n_boot=100)
    dom = fx.dominance_matrix(np.array([10, 1]), np.array([.5, 1]), LAT, acc)
    assert not dom.any()


def test_question_scores_honor_failed_records_even_when_grade_count_matches(tmp_path):
    (tmp_path / 'records.jsonl').write_text(json.dumps({'question_id': 'a', 'error': 'timeout'}) + '\n')
    (tmp_path / 'grades.jsonl').write_text(json.dumps({'question_id': 'a', 'score': 1}) + '\n')
    assert fx.question_scores(tmp_path, n_records=1) == {'a': 0}


def test_mtp_disagreement_keeps_metrics_but_excludes_frontier(tmp_path):
    cid = 'ornith9b-bf16-base.low.mtp1'
    run = make_cohort_run(tmp_path, cid)
    summary = json.loads((run / 'summary.json').read_text())
    (run / 'summary.json').write_text(json.dumps({**summary, 'exact_match_vs_mtp0': .99}))
    an = fx.analyse(tmp_path)
    assert an.rows[0]['eval_score'] == 1
    assert an.rows[0]['layer_latency'] is None and an.deployed is None


def test_current_mtp_run_needs_validated_agreement(tmp_path):
    make_cohort_run(tmp_path, 'ornith9b-bf16-base.low.mtp1')
    an = fx.analyse(tmp_path)
    assert an.rows[0]['layer_latency'] is None and an.deployed is None


def test_capacity_uses_completed_closed_loop_ramp_at_requested_target(tmp_path):
    cid = 'ornith9b-bf16-base.low.mtp0'
    make_cohort_run(tmp_path, cid)
    for stamp, extras in [
        ('1', {'complete': True, 'latency_target_s': 30}),
        ('2', {'complete': False, 'latency_target_s': 30}),
        ('3', {'complete': True, 'latency_target_s': 60}),
        ('4', {'complete': True, 'latency_target_s': 30, 'arrival': 'open'}),
        ('5', {'complete': True, 'latency_target_s': 30, 'context_tokens': 8000}),
    ]:
        out = tmp_path / 'stress' / cid / stamp
        out.mkdir(parents=True)
        (out / 'summary.json').write_text(json.dumps({'max_students': int(stamp), **extras}))
    row = fx.analyse(tmp_path).rows[0]
    assert row['stress_run'] == '1' and row['max_students'] == 1
    row60 = fx.analyse(tmp_path, latency_target_s=60).rows[0]
    assert row60['stress_run'] == '3' and row60['max_students'] == 3


def test_stale_summary_does_not_turn_ungraded_run_into_a_frontier_point(tmp_path):
    cid = 'ornith9b-bf16-base.low.mtp0'
    run = make_cohort_run(tmp_path, cid)
    (run / 'grades.jsonl').write_text(''.join(json.dumps({'question_id': q, 'score': None}) + '\n' for q in ['a', 'b']))
    row = fx.analyse(tmp_path).rows[0]
    assert row['eval_score'] is None and row['layer_latency'] is None


def test_modern_summary_without_question_grades_is_not_ranked(tmp_path):
    run = make_cohort_run(tmp_path, 'ornith9b-bf16-base.low.mtp0')
    (run / 'grades.jsonl').unlink()
    row = fx.analyse(tmp_path).rows[0]
    assert row['eval_score'] == 1
    assert row['layer_latency'] is None


def test_frontier_rejects_different_scored_question_coverage(tmp_path):
    make_cohort_run(tmp_path, 'ornith9b-bf16-base.low.mtp0')
    run = make_cohort_run(tmp_path, 'swift27b-bf16-base.low.mtp0')
    (run / 'grades.jsonl').write_text(json.dumps({'question_id': 'a', 'score': 1}) + '\n' +
        json.dumps({'question_id': 'b', 'score': None}) + '\n')
    with pytest.raises(ValueError, match='cohort|questions|coverage'):
        fx.analyse(tmp_path)
