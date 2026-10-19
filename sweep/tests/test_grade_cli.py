"""grade.py CLI with the judge off: outputs, eval path from run_meta, the judge on/off guard."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sweep import grade as G  # noqa: E402

PLACEHOLDER = ROOT / "evals/placeholder.jsonl"


def make_run(tree, config_id, records, meta=None, stamp="20261015T000000"):
    rd = tree / "runs" / config_id / f"eval-{stamp}"
    rd.mkdir(parents=True)
    m = {"config_id": config_id, "eval_file": str(PLACEHOLDER), "start": "a", "end": "b"}
    m.update(meta or {})
    (rd / "run_meta.json").write_text(json.dumps({k: v for k, v in m.items() if v is not None}))
    (rd / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    return rd


RECS = [
    {"question_id": "numeric_01_rc_time_constant", "answer_text": "τ = RC = 47 ms", "error": None},
    {"question_id": "numeric_03_loaded_divider", "answer_text": "Vout = 6 V"},
    {"question_id": "concept_04_blocking_nonblocking",
     "answer_text": "Use non-blocking (<=) in clocked always blocks."},
    {"question_id": "long_01_rc_handout_partC", "answer_text": "", "error": "timeout"},
    {"question_id": "not_in_eval", "answer_text": "x"},
    {"question_id": "numeric_02_noninverting_gain", "answer_text": ["gain = 11", "gain = 10"]},
]


def rows(rd):
    return [json.loads(ln) for ln in (rd / "grades.jsonl").read_text().splitlines()]


def test_cli_writes_grades_and_meta(tmp_path, capsys):
    rd = make_run(tmp_path, "ornith9b-bf16-base.high.mtp0", RECS)
    assert G.main([str(rd)]) == 0
    r = rows(rd)
    assert [x["question_id"] for x in r] == [x["question_id"] for x in RECS]
    assert [x["record_idx"] for x in r] == list(range(len(RECS)))
    assert [x["score"] for x in r] == [1.0, 0.0, 1.0, 0.0, None, 0.5]
    assert [x["method"] for x in r] == ["numeric", "numeric", "rubric", "rubric", "ungraded", "numeric"]
    assert r[3]["detail"]["error"] == "timeout"
    assert r[5]["detail"]["pass"] is False and len(r[5]["detail"]["samples"]) == 2
    for x in r:
        assert set(x) >= {"question_id", "score", "method", "detail"}
    m = json.loads((rd / "grades_meta.json").read_text())
    assert m["judge"] is None and m["rules_version"] == G.RULES_VERSION
    assert m["n_records"] == 6 and m["n_graded"] == 5 and m["n_ungraded"] == 1 and m["n_pass"] == 2
    assert m["mean_score"] == pytest.approx(2.5 / 5)
    assert m["unknown_questions"] == ["not_in_eval"] and len(m["missing_items"]) == 24 - 5
    assert Path(m["eval_file"]).resolve() == PLACEHOLDER.resolve()
    assert "graded=5" in capsys.readouterr().out


def test_eval_path_from_another_machine_is_remapped(tmp_path):
    rowdy = f"/home/gopal21/AI_ECE_Tutor/{ROOT.name}/evals/placeholder.jsonl"
    rd = make_run(tmp_path, "c1", RECS[:1], meta={"eval_file": rowdy})
    assert G.main([str(rd)]) == 0
    rd2 = make_run(tmp_path, "c2", RECS[:1], meta={"eval_file": "evals/placeholder.jsonl"})
    assert G.main([str(rd2)]) == 0


def test_eval_flag_and_missing_eval(tmp_path, capsys):
    rd = make_run(tmp_path, "c1", RECS[:1], meta={"eval_file": None})
    assert G.main([str(rd)]) == 1
    assert "no --eval" in capsys.readouterr().err
    assert G.main([str(rd), "--eval", str(PLACEHOLDER)]) == 0


def test_invalid_eval_file_is_rejected(tmp_path, capsys):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"id": "a", "category": "c", "messages": [{"role": "user", "content": "q"}],
                               "grading": {"type": "numeric", "value": 1, "unit": "parsecs", "rel_tol": 0.1}}) + "\n")
    rd = make_run(tmp_path, "c1", RECS[:1])
    assert G.main([str(rd), "--eval", str(bad)]) == 1
    assert "parsecs" in capsys.readouterr().err


def test_incomplete_run_refused(tmp_path, capsys):
    rd = make_run(tmp_path, "c1", RECS[:1], meta={"end": None})
    assert G.main([str(rd)]) == 2 and not (rd / "grades.jsonl").exists()
    assert G.main([str(rd), "--allow-incomplete"]) == 0


def test_judge_on_off_mix_guard(tmp_path, capsys):
    a = make_run(tmp_path, "c1", RECS[:2])
    b = make_run(tmp_path, "c2", RECS[:2])
    assert G.main([str(a)]) == 0
    # pretend run a was graded with a judge: grading b judge-off would mix modes
    ma = json.loads((a / "grades_meta.json").read_text())
    (a / "grades_meta.json").write_text(json.dumps({**ma, "judge": "big-judge"}))
    assert G.main([str(b)]) == 2
    err = capsys.readouterr().err
    assert "judge=big-judge" in err and "--force" in err and not (b / "grades.jsonl").exists()
    assert G.main([str(b), "--force"]) == 0
    assert json.loads((b / "grades_meta.json").read_text())["forced_mix"] is True
    # regrading every run in one call switches the whole tree without --force
    assert G.main([str(a), str(b)]) == 0
    assert all(json.loads((d / "grades_meta.json").read_text())["judge"] is None for d in (a, b))
    # a run in a different results tree is unaffected
    other = make_run(tmp_path / "elsewhere", "c3", RECS[:1])
    assert G.main([str(other)]) == 0


def test_same_mode_regrade_is_fine(tmp_path):
    a = make_run(tmp_path, "c1", RECS[:2])
    assert G.main([str(a)]) == 0 and G.main([str(a)]) == 0


def test_results_tree_inference(tmp_path):
    rd = make_run(tmp_path, "c1", RECS[:1])
    assert G.results_tree(rd) == (tmp_path / "runs").resolve()
    loose = tmp_path / "traces" / "batch1"
    loose.mkdir(parents=True)
    assert G.results_tree(loose) == (tmp_path / "traces").resolve()


def test_grade_records_library_api():
    items = G.load_eval(PLACEHOLDER)
    out = G.grade_records(RECS[:3], items)
    assert [G.is_correct(g) for g in out] == [True, False, True]


def test_python_dash_m_entrypoint(tmp_path):
    rd = make_run(tmp_path, "c1", RECS[:3])
    p = subprocess.run([sys.executable, "-m", "sweep.grade", str(rd)], cwd=ROOT,
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert "graded=3" in p.stdout and (rd / "grades.jsonl").exists()


def test_numeric_overflow_does_not_abort_grading_the_run(tmp_path):
    qid = "numeric_01_rc_time_constant"
    records = [
        {"question_id": qid, "seed": 0, "answer_text": "Final answer: 1e309 s"},
        {"question_id": qid, "seed": 1, "answer_text": "Final answer: 47e-3 s"},
        {"question_id": qid, "seed": 2, "answer_text": "Final answer: 1e" + "9" * 5000 + " s"},
        {"question_id": qid, "seed": 3, "answer_text": "Final answer: " + "9" * 400 + " s"},
        {"question_id": qid, "seed": 4, "answer_text": "Final answer: 47 ms"},
    ]
    rd = make_run(tmp_path, "ornith9b-bf16-base.high.mtp0", records)
    p = subprocess.run([sys.executable, "-m", "sweep.grade", str(rd)], cwd=ROOT,
                       capture_output=True, text=True, timeout=10)
    assert p.returncode == 0, p.stderr
    assert [r["score"] for r in rows(rd)] == [0.0, 1.0, 0.0, 0.0, 1.0]
    meta = json.loads((rd / "grades_meta.json").read_text())
    assert (meta["n_records"], meta["n_graded"], meta["n_pass"]) == (5, 5, 2)
    # Saved artifacts must be valid JSON, including invalid-number diagnostics.
    def invalid_constant(value):
        pytest.fail(f"nonfinite JSON constant: {value}")
    for line in (rd / "grades.jsonl").read_text().splitlines():
        json.loads(line, parse_constant=invalid_constant)


def test_grades_preserve_seed_and_failed_partial_answers_count_zero(tmp_path):
    records = [
        {'question_id': 'numeric_02_noninverting_gain', 'seed': 0, 'answer_text': 'gain = 11'},
        {'question_id': 'numeric_02_noninverting_gain', 'seed': 1, 'answer_text': 'gain = 10'},
        {'question_id': 'numeric_01_rc_time_constant', 'seed': 0, 'answer_text': '47 ms', 'error': 'stream disconnected'},
    ]
    rd = make_run(tmp_path, 'c1', records)
    assert G.main([str(rd)]) == 0
    graded = rows(rd)
    assert [g.get('seed') for g in graded] == [0, 1, 0]
    assert [g['score'] for g in graded] == [1.0, 0.0, 0.0]
    from sweep.summarize_run import score_records
    assert score_records(records, graded)[0] == 0.25


def test_failed_judge_question_is_incorrect_even_when_judge_off():
    item = {'id': 'q', 'grading': {'type': 'judge'}}
    result = G.grade_records([{'question_id': 'q', 'answer_text': '', 'error': 'timeout'}], {'q': item})
    assert result[0]['score'] == 0.0


def test_finished_but_incomplete_run_is_refused(tmp_path):
    rd = make_run(tmp_path, 'c1', RECS[:1], meta={'complete': False})
    assert G.main([str(rd)]) == 2
    assert not (rd / 'grades.jsonl').exists()
