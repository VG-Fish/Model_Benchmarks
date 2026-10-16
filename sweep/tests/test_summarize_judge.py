"""Run summaries keep the requested sweep judge when invoking the separate grader."""
import json
from types import SimpleNamespace

from sweep import summarize_run as S


def test_summary_propagates_judge_from_run_metadata(tmp_path, monkeypatch):
    (tmp_path / 'run_meta.json').write_text(json.dumps({
        'judge': 'separate-judge', 'judge_base_url': 'http://judge:8000/v1', 'complete': True}))
    calls = []
    def invoke(cmd, **kwargs):
        calls.append(cmd)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(S.subprocess, 'run', invoke)
    S.summarize(tmp_path)
    assert calls
    cmd = calls[0]
    assert cmd[cmd.index('--judge') + 1] == 'separate-judge'
    assert cmd[cmd.index('--judge-url') + 1] == 'http://judge:8000/v1'


def test_error_records_cannot_retain_positive_stale_grades():
    records = [{'question_id': 'a', 'error': 'timeout'}, {'question_id': 'b'}]
    grades = [{'question_id': 'a', 'score': 1}, {'question_id': 'b', 'score': 1}]
    assert S.score_records(records, grades) == (0.5, 2)
