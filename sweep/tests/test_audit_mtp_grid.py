"""Independent saved-grid audit catches corrupt evidence and false qualification."""
import csv
import hashlib
import importlib
import json
from pathlib import Path

import pytest

KEY = 'ornith9b-bf16-base'
LEVELS = ('off', 'low', 'medium', 'high')


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def write_lines(path, rows):
    path.write_text(''.join(json.dumps(x)+'\n' for x in rows))


@pytest.fixture
def grid(tmp_path):
    dataset = tmp_path/'eval.jsonl'
    write_lines(dataset, [{'id': f'q{i}'} for i in range(50)])
    fingerprint = hashlib.sha256(dataset.read_bytes()).hexdigest()
    best = {}
    for level in LEVELS:
        depths = {}
        for k in range(4):
            cid = f'{KEY}.{level}.mtp{k}'
            run = tmp_path/'runs'/cid/'mtpcheck-20261019T000000'
            flags = ['/checkpoint', '--kv-cache-memory-bytes', '32G',
                     '--no-enable-prefix-caching']
            if k:
                flags += ['--speculative-config', json.dumps({'method': 'mtp', 'num_speculative_tokens': k})]
            meta = {'config_id': cid, 'ckpt_key': KEY, 'level': level, 'k': k,
                    'kind': 'mtpcheck', 'option': None, 'complete': True, 'n_questions': 50,
                    'n_requests': 50, 'n_done': 50, 'n_errors': 0, 'sampling': 'greedy',
                    'sampling_params': {'temperature': 0.0}, 'seeds': [0], 'concurrency': 8,
                    'eval_sha256': fingerprint, 'budget_tokens': None, 'cap_tokens': None,
                    'max_model_len': 16384, 'answer_max_tokens': 2048, 'request_extras': {},
                    'checkpoint_path': '/checkpoint', 'served_flags': flags,
                    'vllm_version': '0.30.0', 'job_id': str(100+k), 'node': 'fixture'}
            write_json(run/'run_meta.json', meta)
            rows = [{'question_id': f'q{i}', 'seed': 0, 'answer_text': f'{k}:{i}',
                     'total_s': 10.0 if not k else 1.0, 'finish_reason': 'stop', 'error': ''}
                    for i in range(50)]
            write_lines(run/'records.jsonl', rows)
            write_json(run/'summary.json', {'n': 50, 'n_errors': 0, 'p90_total_s': 10.0 if not k else 1.0})
            depths[str(k)] = {'eligible': not k, 'exact_match_vs_mtp0': 0.0 if k else 1.0,
                              'p90_total_s': 10.0 if not k else 1.0}
            stress = tmp_path/'stress'/cid/'20261019T010000'
            sm = {**meta, 'kind': 'stress', 'arrival': 'closed', 'context_tokens': None,
                  'questions_per_student': 2, 'n_questions': 50}
            write_json(stress/'run_meta.json', sm)
            write_json(stress/'summary.json', {'n_steps': 1, 'max_students': 0,
                                              'min_fail_students': 1, 'end_rule': 'latency',
                                              'latency_target_s': 30.0})
            with (stress/'steps.csv').open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=['students','passed','fail_rule','p90_total','errors','preemptions'])
                writer.writeheader()
                writer.writerow({'students':1,'passed':0,'fail_rule':'latency','p90_total':40,
                                 'errors':0,'preemptions':0})
            step = stress/'steps/001-students1'
            write_json(step/'step_meta.json', {'students':1,'n_requests':2,'n_done':2,
                                              'n_errors':0,'complete':True,'preemptions':0})
            write_lines(step/'records.jsonl', [dict(rows[i], student_id=0, student_question=i,
                                                   concurrency=1, total_s=40.0) for i in range(2)])
        best[level] = {'best_k':0,'min_match':1.0,'depths':depths}
    write_json(tmp_path/f'mtp_best_{KEY}.json', {KEY:best})
    return tmp_path, dataset


def audit(grid):
    return importlib.import_module('sweep.audit_mtp_grid').audit_grid(*grid, keys=[KEY])


def entry(report, level='off', k=1):
    return next(x for x in report['configurations'] if x['level']==level and x['k']==k)


def run_path(grid, level='off', k=1):
    return grid[0]/'runs'/f'{KEY}.{level}.mtp{k}'/'mtpcheck-20261019T000000'


def test_complete_grid_rejects_faster_disagreeing_depths(grid):
    result = audit(grid)
    assert result['status'] == 'complete'
    assert result['agreement_complete'] == result['capacity_complete'] == 16
    assert result['missing_configurations'] == []
    assert all(x['recomputed_best_k']==0 and x['saved_selection_valid'] for x in result['selections'])
    assert entry(result)['agreement']['eligible'] is False


@pytest.mark.parametrize('mutation', ['missing', 'duplicate'])
def test_fifty_lines_do_not_certify_missing_or_duplicated_question_coverage(grid, mutation):
    p = run_path(grid)/'records.jsonl'
    rows = [json.loads(x) for x in p.read_text().splitlines()]
    rows = rows[:-1] if mutation=='missing' else rows[:-1]+[rows[0]]
    write_lines(p, rows)
    row = entry(audit(grid))
    assert row['agreement']['complete'] is False
    assert row['agreement']['integrity_errors']


def test_empty_answer_is_preserved_as_completed_but_ineligible_benchmark_failure(grid):
    p = run_path(grid)/'records.jsonl'
    rows = [json.loads(x) for x in p.read_text().splitlines()]
    rows[0]['answer_text'] = ''
    write_lines(p, rows)
    row = entry(audit(grid))
    assert row['agreement']['complete'] is True
    assert row['agreement']['eligible'] is False
    assert row['agreement']['invalid_responses'] == [{'question_id':'q0','seed':0,'reason':'empty_answer'}]


def test_saved_selection_cannot_qualify_a_disagreeing_depth(grid):
    p = grid[0]/f'mtp_best_{KEY}.json'
    saved = json.loads(p.read_text())
    saved[KEY]['off']['best_k'] = 1
    saved[KEY]['off']['depths']['1']['eligible'] = True
    write_json(p,saved)
    result = audit(grid)
    assert result['status'] == 'integrity_failures'
    assert next(x for x in result['selections'] if x['level']=='off')['saved_selection_valid'] is False


def test_missing_step_payload_prevents_capacity_certification(grid):
    p = grid[0]/'stress'/f'{KEY}.off.mtp1'/'20261019T010000/steps/001-students1/records.jsonl'
    p.unlink()
    row = entry(audit(grid))
    assert row['capacity']['complete'] is False
    assert row['capacity']['integrity_errors']


def test_capacity_failure_boundary_and_zero_capacity_are_valid_measurements(grid):
    row = entry(audit(grid))
    assert row['capacity']['complete'] is True
    assert row['capacity']['max_students'] == 0
    assert row['capacity']['end_rule'] == 'latency'


def test_repeated_student_question_cannot_replace_a_missing_request(grid):
    p = grid[0]/'stress'/f'{KEY}.off.mtp1'/'20261019T010000/steps/001-students1/records.jsonl'
    rows = [json.loads(x) for x in p.read_text().splitlines()]
    write_lines(p,[rows[0],rows[0]])
    assert entry(audit(grid))['capacity']['complete'] is False


@pytest.mark.parametrize('mismatch', ['kv', 'version'])
def test_changed_fixed_profile_is_not_runtime_compatible(grid, mismatch):
    p = run_path(grid)/'run_meta.json'
    m = json.loads(p.read_text())
    if mismatch=='kv':
        m['served_flags'][2] = '16G'
    else:
        m['vllm_version'] = '0.31.0'
    write_json(p,m)
    row = entry(audit(grid))
    assert row['agreement']['runtime_compatible'] is False
    assert row['agreement']['eligible'] is False
    assert row['agreement']['complete'] is False
    assert row['agreement']['integrity_errors']


def test_exact_answers_under_a_different_kv_dtype_cannot_qualify(grid):
    path = run_path(grid)
    rows = [json.loads(x) for x in (run_path(grid,k=0)/'records.jsonl').read_text().splitlines()]
    for row in rows:
        row['total_s'] = 1.0
    write_lines(path/'records.jsonl',rows)
    m = json.loads((path/'run_meta.json').read_text())
    m['served_flags'] += ['--kv-cache-dtype','fp8']
    write_json(path/'run_meta.json',m)
    row = entry(audit(grid))
    assert row['agreement']['n_matching'] == 50
    assert row['agreement']['eligible'] is False
    assert row['agreement']['runtime_compatible'] is False


def test_capacity_checkpoint_must_match_its_agreement_evidence(grid):
    p = grid[0]/'stress'/f'{KEY}.off.mtp1'/'20261019T010000/run_meta.json'
    m = json.loads(p.read_text())
    m['checkpoint_path'] = '/other-weights'
    m['served_flags'][0] = '/other-weights'
    write_json(p,m)
    row = entry(audit(grid))
    assert row['capacity']['complete'] is False
    assert row['capacity']['integrity_errors']


def test_missing_last_depth_is_reported_as_pending_not_complete(grid):
    import shutil
    for level in LEVELS:
        shutil.rmtree(grid[0]/'runs'/f'{KEY}.{level}.mtp3')
        shutil.rmtree(grid[0]/'stress'/f'{KEY}.{level}.mtp3')
    result = audit(grid)
    assert result['status'] == 'incomplete'
    assert result['agreement_complete'] == result['capacity_complete'] == 12
    assert len(result['missing_configurations']) == 4
    assert all(x['recomputed_best_k']==0 for x in result['selections'])
