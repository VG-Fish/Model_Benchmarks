"""Exercise real grading/summary files, history preservation and restart recovery."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'regrade_runs.py'


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + '\n')


def jsonlines(path, rows):
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RegradeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='ece-regrade-')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.eval = self.root / 'eval.jsonl'
        items = [
            {'id': 'q0', 'category': 'resistor', 'messages': [{'role': 'user', 'content': 'Resistance?'}],
             'grading': {'type': 'numeric', 'value': 3000, 'unit': 'ohm', 'rel_tol': .01}},
            {'id': 'q1', 'category': 'diagnosis', 'messages': [{'role': 'user', 'content': 'Which?'}],
             'grading': {'type': 'exact', 'answers': ['B'], 'match': 'choice'}},
            {'id': 'q2', 'category': 'rc', 'messages': [{'role': 'user', 'content': 'Time constant?'}],
             'grading': {'type': 'numeric', 'value': .047, 'unit': 's', 'rel_tol': .01}},
        ]
        jsonlines(self.eval, items)
        self.sha = digest(self.eval)
        self.run = self.root / 'runs/ornith9b-bf16-base.off.mtp0/eval-20260101'
        self.run.mkdir(parents=True)
        records = [{'question_id': f'q{i}', 'seed': 0, 'answer_text': answer, 'error': '',
                    'finish_reason': 'stop', 'total_s': 1.0, 'ttft_s': .1, 'ttfa_s': .1,
                    'reasoning_tokens': 0, 'answer_tokens': 5, 'hit_cap': False, 'hit_budget': False}
                   for i, answer in enumerate(('Final answer: 3 kohm', 'Final answer: B', 'Final answer: 47 ms'))]
        jsonlines(self.run / 'records.jsonl', records)
        write(self.run / 'run_meta.json', {'config_id': 'ornith9b-bf16-base.off.mtp0',
              'ckpt_key': 'ornith9b-bf16-base', 'model': 'ornith9b', 'fmt': 'bf16', 'train': 'base',
              'level': 'off', 'k': 0, 'kind': 'eval', 'sampling': 'greedy', 'concurrency': 8,
              'complete': True, 'n_questions': 3, 'n_requests': 3, 'n_done': 3, 'n_errors': 0,
              'start_utc': '2026-01-01T00:00:00Z', 'end_utc': '2026-01-01T00:00:03Z',
              'eval_file': str(self.eval), 'eval_sha256_16': self.sha[:16]})
        jsonlines(self.run / 'grades.jsonl', [{'question_id': f'q{i}', 'seed': 0, 'record_idx': i,
                  'score': 0.0, 'method': 'numeric', 'detail': {'pass': False}} for i in range(3)])
        write(self.run / 'grades_meta.json', {'rules_version': 'legacy-0', 'n_records': 3,
              'n_graded': 3, 'n_ungraded': 0, 'n_pass': 0, 'judge': None, 'eval_sha256': self.sha})
        write(self.run / 'summary.json', {'eval_score': 0, 'n': 3, 'complete': True})
        self.original = {name: (self.run / name).read_bytes() for name in
                         ('records.jsonl', 'run_meta.json', 'grades.jsonl', 'grades_meta.json', 'summary.json')}

    def invoke(self, want=0):
        result = subprocess.run([sys.executable, str(SCRIPT), '--results', str(self.root),
                                 '--eval-file', str(self.eval)], capture_output=True, text=True,
                                env=os.environ.copy(), timeout=20)
        self.assertEqual(result.returncode, want, result.stderr + result.stdout)
        return json.loads(result.stdout)

    def assert_raw_unchanged(self):
        for name in ('records.jsonl', 'run_meta.json'):
            self.assertEqual((self.run / name).read_bytes(), self.original[name])

    def test_upgrade_archives_originals_and_refreshes_real_scores_without_regeneration(self):
        result = self.invoke()
        self.assertEqual(len(result['updated']), 1)
        row = result['updated'][0]
        self.assertEqual((row['old_pass'], row['new_pass'], row['pass_delta']), (0, 3, 3))
        self.assertEqual(row['raw_sha256_before'], row['raw_sha256_after'])
        self.assertEqual(row['raw_sha256_before']['records.jsonl'], hashlib.sha256(self.original['records.jsonl']).hexdigest())
        self.assert_raw_unchanged()
        history = self.run / 'grading_history/legacy-0'
        for name in ('grades.jsonl', 'grades_meta.json', 'summary.json'):
            self.assertEqual((history / name).read_bytes(), self.original[name])
        grades = [json.loads(line) for line in (self.run / 'grades.jsonl').read_text().splitlines()]
        self.assertEqual([row['score'] for row in grades], [1.0, 1.0, 1.0])
        self.assertEqual(json.loads((self.run / 'summary.json').read_text())['eval_score'], 1.0)

    def test_current_rule_version_is_an_idempotent_skip(self):
        self.invoke()
        files = list(self.run.rglob('*'))
        before = {str(p): (digest(p), p.stat().st_mtime_ns) for p in files if p.is_file()}
        result = self.invoke()
        self.assertEqual(result['updated'], [])
        self.assertEqual(len(result['already_current']), 1)
        self.assertEqual(before, {str(p): (digest(p), p.stat().st_mtime_ns) for p in files if p.is_file()})

    def test_incomplete_run_is_skipped_without_changes(self):
        value = json.loads((self.run / 'run_meta.json').read_text()); value['complete'] = False
        write(self.run / 'run_meta.json', value)
        result = self.invoke()
        self.assertEqual(len(result['incomplete']), 1)
        self.assertEqual((self.run / 'grades.jsonl').read_bytes(), self.original['grades.jsonl'])
        self.assertFalse((self.run / 'grading_history').exists())

    def test_missing_pending_grade_pair_is_not_created(self):
        (self.run / 'grades_meta.json').unlink()
        result = self.invoke()
        self.assertEqual(len(result['pending']), 1)
        self.assertFalse((self.run / 'grades_meta.json').exists())
        self.assertFalse((self.run / 'grading_history').exists())

    def test_mismatched_eval_fingerprint_is_refused_before_archiving(self):
        value = json.loads((self.run / 'run_meta.json').read_text()); value['eval_sha256_16'] = '0' * 16
        write(self.run / 'run_meta.json', value)
        result = self.invoke(want=1)
        self.assertEqual(len(result['errors']), 1)
        self.assertFalse((self.run / 'grading_history/legacy-0').exists())
        self.assertEqual((self.run / 'grades.jsonl').read_bytes(), self.original['grades.jsonl'])

    def test_judge_enabled_grades_are_refused(self):
        value = json.loads((self.run / 'grades_meta.json').read_text()); value['judge'] = 'external-model'
        write(self.run / 'grades_meta.json', value)
        result = self.invoke(want=1)
        self.assertEqual(len(result['errors']), 1)
        self.assertFalse((self.run / 'grading_history/legacy-0').exists())
        self.assertEqual((self.run / 'grades.jsonl').read_bytes(), self.original['grades.jsonl'])

    def test_resume_after_grade_write_preserves_original_history(self):
        self.invoke()
        history = self.run / 'grading_history/legacy-0'
        saved = {p.name: p.read_bytes() for p in history.iterdir() if p.is_file()}
        # A process stopped after grades were written but before grade metadata/summary.
        (self.run / 'grades_meta.json').write_bytes(self.original['grades_meta.json'])
        (self.run / 'summary.json').write_bytes(self.original['summary.json'])
        result = self.invoke()
        self.assertEqual(len(result['updated']), 1)
        self.assertEqual(saved, {p.name: p.read_bytes() for p in history.iterdir() if p.is_file()})
        self.assertEqual(json.loads((self.run / 'summary.json').read_text())['eval_score'], 1.0)
        self.assert_raw_unchanged()

    def test_resume_after_metadata_write_recovers_missing_summary_without_regrading(self):
        self.invoke()
        grade_before = {name: (digest(self.run / name), (self.run / name).stat().st_mtime_ns)
                        for name in ('grades.jsonl', 'grades_meta.json')}
        transaction = self.run / 'grading_history/upgrade_state.json'
        value = json.loads(transaction.read_text()); value['state'] = 'pending'
        write(transaction, value)
        (self.run / 'summary.json').unlink()
        result = self.invoke()
        self.assertEqual(len(result['updated']), 1)
        self.assertEqual(result['updated'][0]['action'], 'recovered_summary')
        self.assertEqual(grade_before, {name: (digest(self.run / name), (self.run / name).stat().st_mtime_ns)
                                      for name in grade_before})
        self.assertEqual(json.loads((self.run / 'summary.json').read_text())['eval_score'], 1.0)
        self.assert_raw_unchanged()

    def test_unsafe_history_version_is_refused(self):
        value = json.loads((self.run / 'grades_meta.json').read_text()); value['rules_version'] = '../escape'
        write(self.run / 'grades_meta.json', value)
        self.invoke(want=1)
        self.assertFalse((self.run / 'escape').exists())
        self.assertEqual((self.run / 'grades.jsonl').read_bytes(), self.original['grades.jsonl'])


if __name__ == '__main__':
    unittest.main()
