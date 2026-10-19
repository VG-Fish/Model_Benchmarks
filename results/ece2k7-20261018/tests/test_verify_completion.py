"""Real-file completion contracts for the one ECE experiment; no mocks or remote jobs."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'verify_completion.py'
CORE = ['ornith9b-bf16-base', 'ornith9b-nvfp4-base', 'swift27b-bf16-base',
        'swift27b-nvfp4-base-ukisai', 'q36a3b-nvfp4-base']
BASELINES = [
    'ornith9b-bf16-base.off.mtp0', 'ornith9b-nvfp4-base.off.mtp0',
    'swift27b-bf16-base.off.mtp0', 'swift27b-nvfp4-base-ukisai.off.mtp0',
    'q36a3b-nvfp4-base.off.mtp0', 'qwen359b-bf16-base.off.mtp0',
    'qwen3827b-fp8-base.off.mtp0', 'qwen36a3b-fp8-base.off.mtp0',
    'swiftv127b-bf16-base.off.mtp0', 'nemo74b-iq2-base.off.dfl0',
    'gemma4e2b-bf16-base.off.mtp0', 'gemma4e2b-bf16-qlora.off.mtp0',
    'gemma4a4b-bf16-base.off.mtp0', 'gemma431b-bf16-base.off.mtp0',
    'gemma431b-w4a16-base.off.mtp0', 'gemma431b-bf16-qlora.off.mtp0',
    'gemma431b-w4a16-qlora.off.mtp0', 'ornith9bsmoke-bf16-qlora.off.mtp0',
    'gemma431b-gguf_ud_q4_k_xl-base.off.mtp0',
]
CID = 'q36a3b-nvfp4-base.off.mtp0'
PICKS = [{'key': 'q36a3b-nvfp4-base', 'k': 0, 'levels': ['off']}]
SAMPLING = {'temperature': 1.0, 'top_p': .95, 'top_k': 20, 'min_p': 0.0,
            'presence_penalty': 0.0, 'repetition_penalty': 1.0}


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + '\n')


def lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


class CompletionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='ece-completion-')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.eval = self.root / 'ece.jsonl'
        lines(self.eval, [{'id': f'q{i}', 'messages': [{'role': 'user', 'content': f'Question {i}'}]}
                          for i in range(72)])
        self.sha = hashlib.sha256(self.eval.read_bytes()).hexdigest()
        required = set(BASELINES)
        required.update(f'{key}.{level}.mtp0' for key in CORE for level in ('off', 'low', 'medium', 'high'))
        required.update(f'nemo74b-iq2-base.{level}.dfl0' for level in ('low', 'medium', 'high'))
        for cid in required:
            self.make_run(cid)
        # A failed older attempt must not override complete measured artifacts.
        dump(self.root / 'gemma_controller.json', {'state': 'finished', 'jobs': [
            {'status': 'failed', 'profile': {'key': 'gemma4-e2b-bf16-lora'}}]})
        dump(self.root / 'sampling_provenance.json', {'models': {'q36a3b': {'sampling_params': SAMPLING}}})

    def make_run(self, cid, *, card=False, name=None):
        out = self.root / 'runs' / cid / (name or ('eval-20260102' if card else 'eval-20260101'))
        seeds = [0, 1, 2] if card else [0]
        records = [{'question_id': f'q{i}', 'seed': seed, 'answer_text': 'Final answer: 1 V',
                    'error': '', 'finish_reason': 'stop'} for seed in seeds for i in range(72)]
        meta = {'config_id': cid, 'kind': 'eval', 'complete': True, 'sampling': 'card' if card else 'greedy',
                'seeds': seeds, 'concurrency': 8, 'n_questions': 72, 'n_requests': len(records),
                'n_done': len(records), 'n_errors': 0, 'n_samples': 1,
                'eval_sha256_16': self.sha[:16], 'server_dir': '/servers/fixture-900',
                'sampling_params': SAMPLING if card else {'temperature': 0.0}}
        dump(out / 'run_meta.json', meta)
        lines(out / 'records.jsonl', records)
        grades = [{'question_id': r['question_id'], 'seed': r['seed'], 'record_idx': i,
                   'score': 1.0, 'detail': {'pass': True}, 'method': 'numeric'} for i, r in enumerate(records)]
        lines(out / 'grades.jsonl', grades)
        dump(out / 'grades_meta.json', {'n_records': len(records), 'n_graded': len(records),
                                       'n_ungraded': 0, 'n_pass': len(records), 'eval_sha256': self.sha,
                                       'judge': None})
        dump(out / 'summary.json', {'complete': True, 'n': len(records), 'n_errors': 0,
                                   'p90_total_s': 1.0, 'eval_score': 1.0, 'grade_error': None})
        return out

    def extra(self, arrival, context):
        out = self.root / 'core/stress_extra' / CID / f'20260102-{arrival}-{context or "retrieved"}'
        meta = {'config_id': CID, 'complete': True, 'arrival': arrival, 'context_tokens': context,
                'eval_sha256_16': self.sha[:16], 'server_dir': '/servers/fixture-900',
                'n_steps': 1, 'end_rule': 'latency', 'n_questions': 50}
        dump(out / 'run_meta.json', meta)
        dump(out / 'summary.json', meta)
        csv_name = 'rates.csv' if arrival == 'open' else 'steps.csv'
        (out / csv_name).write_text('students,passed,errors\n1,False,0\n')
        step = out / 'steps/001-fixture'
        dump(step / 'step_meta.json', {'complete': True, 'n_requests': 1, 'n_done': 1,
                                      'n_errors': 0, 'warmup': {'errors': 0}})
        lines(step / 'records.jsonl', [{'question_id': 'q0', 'seed': 0, 'error': '', 'finish_reason': 'stop'}])
        lines(step / 'metrics.jsonl', [{'epoch': 1, 'metrics': {'some_counter': 1}}])
        return out

    def card_fixture(self):
        run = self.make_run(CID, card=True)
        for arrival, context in [('open', None), ('closed', 2048), ('closed', 8192)]:
            self.extra(arrival, context)
        return run

    def verify(self, picks=(), *, want=True):
        manifest = self.root / 'picks.json'
        dump(manifest, list(picks))
        result = subprocess.run([sys.executable, str(SCRIPT), '--results', str(self.root),
                                 '--eval-file', str(self.eval), '--confirmed-picks', str(manifest)],
                                text=True, capture_output=True, timeout=20)
        self.assertEqual(result.returncode, 0 if want else 1, result.stderr + result.stdout)
        data = json.loads(result.stdout)
        self.assertEqual(data['complete'], want, data)
        return data

    def test_all_37_baselines_include_completed_e2b_loop_as_quality_issue(self):
        out = self.root / 'runs/gemma4e2b-bf16-qlora.off.mtp0/eval-20260101'
        records = read_lines(out / 'records.jsonl')
        records[0].update(error='non_natural_completion: length', finish_reason='length')
        lines(out / 'records.jsonl', records)
        for name in ('run_meta.json', 'summary.json'):
            value = json.loads((out / name).read_text()); value['n_errors'] = 1; dump(out / name, value)
        grades = read_lines(out / 'grades.jsonl'); grades[0].update(score=0.0, detail={'pass': False})
        lines(out / 'grades.jsonl', grades)
        value = json.loads((out / 'grades_meta.json').read_text()); value['n_pass'] = 71
        dump(out / 'grades_meta.json', value)
        data = self.verify()
        self.assertEqual(data['evidence']['standalone_baselines'], 19)
        self.assertEqual(data['evidence']['core_greedy_configs'], 20)
        self.assertEqual(len(data['evidence']['greedy_runs']), 37)
        self.assertTrue(any(row['config_id'].startswith('gemma4e2b-bf16-qlora') for row in data['quality_issues']))

    def test_missing_standalone_variant_is_not_complete(self):
        shutil.rmtree(self.root / 'runs/qwen359b-bf16-base.off.mtp0')
        self.assertTrue(self.verify(want=False)['missing'])

    def test_empty_confirmed_levels_cannot_silently_skip_confirmation(self):
        self.verify([{'key': 'q36a3b-nvfp4-base', 'k': 0, 'levels': []}], want=False)

    def test_missing_core_high_level_is_not_complete(self):
        shutil.rmtree(self.root / 'runs/ornith9b-nvfp4-base.high.mtp0')
        self.verify(want=False)

    def test_a_new_incomplete_retry_does_not_hide_a_complete_baseline(self):
        out = self.make_run(CID, name='eval-20260103')
        value = json.loads((out / 'run_meta.json').read_text()); value['complete'] = False
        dump(out / 'run_meta.json', value)
        self.verify()

    def test_grade_meta_counts_cannot_replace_real_grades(self):
        p = self.root / 'runs/qwen359b-bf16-base.off.mtp0/eval-20260101/grades.jsonl'
        lines(p, read_lines(p)[:-1])
        self.verify(want=False)

    def test_correct_card_coverage_and_all_three_extras_complete(self):
        run = self.card_fixture()
        grades = read_lines(run / 'grades.jsonl'); grades[0].update(score=0.0, detail={'pass': False})
        lines(run / 'grades.jsonl', grades)
        value = json.loads((run / 'grades_meta.json').read_text()); value['n_pass'] = 215
        dump(run / 'grades_meta.json', value)
        data = self.verify(PICKS)
        self.assertEqual(len(data['evidence']['card_runs']), 1)
        self.assertEqual(len(data['evidence']['stress_extra'][CID]), 3)

    def test_duplicate_record_is_not_216_question_seed_pairs(self):
        out = self.card_fixture()
        rows = read_lines(out / 'records.jsonl'); rows[-1] = dict(rows[0]); lines(out / 'records.jsonl', rows)
        self.verify(PICKS, want=False)

    def test_card_with_only_two_seeds_is_incomplete(self):
        out = self.card_fixture()
        for name in ('records.jsonl', 'grades.jsonl'):
            lines(out / name, [r for r in read_lines(out / name) if r['seed'] != 2])
        self.verify(PICKS, want=False)

    def test_nonterminal_card_answer_is_incomplete_even_with_passing_grade(self):
        out = self.card_fixture()
        rows = read_lines(out / 'records.jsonl'); rows[0]['finish_reason'] = 'length'
        lines(out / 'records.jsonl', rows)
        self.verify(PICKS, want=False)

    def test_failed_card_request_is_incomplete_even_with_passing_grade(self):
        out = self.card_fixture()
        rows = read_lines(out / 'records.jsonl'); rows[0]['error'] = 'disconnected'
        lines(out / 'records.jsonl', rows)
        self.verify(PICKS, want=False)

    def test_null_grade_cannot_be_covered_by_claimed_216_count(self):
        out = self.card_fixture()
        rows = read_lines(out / 'grades.jsonl'); rows[0]['score'] = None
        lines(out / 'grades.jsonl', rows)
        self.verify(PICKS, want=False)

    def test_wrong_eval_hash_is_not_complete(self):
        out = self.card_fixture()
        value = json.loads((out / 'grades_meta.json').read_text()); value['eval_sha256'] = '0' * 64
        dump(out / 'grades_meta.json', value)
        self.verify(PICKS, want=False)

    def test_missing_8k_supplement_is_not_complete(self):
        self.card_fixture()
        shutil.rmtree(self.root / 'core/stress_extra' / CID / '20260102-closed-8192')
        self.verify(PICKS, want=False)

    def test_stress_complete_claim_cannot_hide_an_incomplete_step(self):
        self.card_fixture()
        out = self.root / 'core/stress_extra' / CID / '20260102-closed-8192/steps/001-fixture'
        dump(out / 'step_meta.json', {'complete': False, 'n_requests': 1, 'n_done': 0})
        self.verify(PICKS, want=False)

    def test_extra_from_another_server_cannot_certify_current_confirmation(self):
        self.card_fixture()
        out = self.root / 'core/stress_extra' / CID / '20260102-closed-8192'
        for name in ('run_meta.json', 'summary.json'):
            value = json.loads((out / name).read_text()); value['server_dir'] = '/servers/wrong-899'
            dump(out / name, value)
        self.verify(PICKS, want=False)


if __name__ == '__main__':
    unittest.main()
