"""Verify the pinned ECE experiment from measured artifacts, without inference or scheduling.

verify(results_root, eval_file, confirmed_picks=None) returns a JSON-serializable verdict.
An explicit empty list checks greedy coverage only; None loads confirmation_manifest.json.
Completed baseline request failures/truncations are quality issues, not missing evaluations.
Card confirmation requires all 216 error-free, naturally terminated, actually graded responses.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

CORE_KEYS = ('ornith9b-bf16-base', 'ornith9b-nvfp4-base', 'swift27b-bf16-base',
             'swift27b-nvfp4-base-ukisai', 'q36a3b-nvfp4-base')
# Pinned scope: the validated inventory and reference profiles for this experiment.
# Do not derive expectations from scores.csv: a missing model would disappear from that file.
BASELINES = (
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
)
LEVELS = ('off', 'low', 'medium', 'high')


def read(path):
    return json.loads(path.read_text())


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(data, digest):
    expected = [('eval_sha256', digest), ('eval_sha256_16', digest[:16])]
    require(any(data.get(key) for key, _ in expected), 'missing eval fingerprint')
    for key, value in expected:
        if key in data:
            require(data[key] == value, f'{key} mismatch')


def pairs(rows):
    require(all(isinstance(row.get('question_id'), str) and type(row.get('seed')) is int
                for row in rows), 'invalid question/seed fields')
    return [(row['question_id'], row['seed']) for row in rows]


def check_run(path, cid, sampling, ids, digest, card_params):
    meta, summary, grading = (read(path / name) for name in
                              ('run_meta.json', 'summary.json', 'grades_meta.json'))
    require(meta.get('config_id') == cid and meta.get('kind') == 'eval', 'not this full evaluation')
    require(meta.get('complete') is True, 'evaluation is incomplete')
    require(meta.get('sampling', 'greedy') == sampling, 'different sampling protocol')
    seeds = [0, 1, 2] if sampling == 'card' else [0]
    require(meta.get('seeds') == seeds and meta.get('n_samples') == 1, 'different seeds/sample count')
    require(meta.get('concurrency') == 8 and meta.get('n_questions') == 72, 'different reference workload')
    fingerprint(meta, digest)
    fingerprint(grading, digest)
    require(not grading.get('eval_sha256_mismatch') and not grading.get('judge') and not meta.get('judge'),
            'invalid eval/judge provenance')
    records, grades = jsonl(path / 'records.jsonl'), jsonl(path / 'grades.jsonl')
    expected = {(qid, seed) for qid in ids for seed in seeds}
    record_pairs, grade_pairs = pairs(records), pairs(grades)
    for label, actual in (('records', record_pairs), ('grades', grade_pairs)):
        require(len(actual) == len(expected) and set(actual) == expected,
                f'{label} do not cover each question/seed exactly once')
    for label in ('n_requests', 'n_done'):
        require(meta.get(label) == len(expected), f'{label} does not match actual coverage')
    for label in ('n_records', 'n_graded'):
        require(grading.get(label) == len(expected), f'grade {label} does not match actual coverage')
    require(grading.get('n_ungraded') == 0, 'ungraded answers')
    require(not grading.get('missing_items') and not grading.get('unknown_questions'), 'unknown/missing graded IDs')
    for index, grade in enumerate(grades):
        score = grade.get('score')
        require(type(score) in (int, float) and math.isfinite(score) and 0 <= score <= 1,
                'missing, nonfinite or invalid actual grade score')
        if 'record_idx' in grade:
            pos = grade['record_idx']
            require(type(pos) is int and 0 <= pos < len(records) and grade_pairs[index] == record_pairs[pos],
                    'grade does not identify its measured record')
        require(grade.get('method') not in ('judge', 'ungraded'), 'unexpected grading method')
    passed = sum(grade.get('detail', {}).get('pass') is True for grade in grades)
    require(grading.get('n_pass') == passed, 'pass count disagrees with actual grade values')
    for grade in grades:
        require((grade.get('detail', {}).get('pass') is True) == (grade['score'] == 1.0),
                'grade score/pass disagrees for this binary-rule eval')
    errors = sum(bool(row.get('error')) for row in records)
    nonterminal = sum(row.get('finish_reason') != 'stop' for row in records)
    empty = sum(not isinstance(row.get('answer_text'), str) or not row['answer_text'].strip() for row in records)
    require(meta.get('n_errors') == errors, 'request error count disagrees with records')
    if sampling == 'card':
        require(not errors and not nonterminal and not empty, 'card responses must be error-free and naturally terminal')
        require(meta.get('sampling_params') == card_params, 'card sampling differs from verified publisher settings')
    require(not summary.get('grade_error'), 'summary reports a grading failure')
    require(summary.get('complete') is True and summary.get('n') == len(expected), 'incomplete summary')
    return meta, {'run': str(path), 'records': len(records), 'correct': passed,
                  'request_errors': errors, 'nonterminal_answers': nonterminal, 'empty_answers': empty}


def candidates(root, kind, cid, pattern):
    found = {}
    for base in (root, root / 'core'):
        for path in (base / kind / cid).glob(pattern):
            if path.is_dir():
                found[str(path.resolve())] = path
    return sorted(found.values(), key=lambda path: path.name, reverse=True)


def find_run(root, cid, sampling, ids, digest, card_params=None):
    failures = []
    for path in candidates(root, 'runs', cid, 'eval-*'):
        try:
            return check_run(path, cid, sampling, ids, digest, card_params), failures
        except (OSError, ValueError, TypeError, KeyError) as error:
            failures.append({'run': str(path), 'reason': str(error)})
    return None, failures


def check_stress(path, cid, arrival, context, ids, digest, card_meta):
    meta, summary = read(path / 'run_meta.json'), read(path / 'summary.json')
    for data in (meta, summary):
        require(data.get('complete') is True and data.get('config_id') == cid, 'incomplete or different supplemental run')
        require(data.get('arrival') == arrival and data.get('context_tokens') == context, 'different supplemental workload')
        fingerprint(data, digest)
        require(data.get('server_dir') and data['server_dir'] == card_meta.get('server_dir'),
                'supplemental workload belongs to another confirmation server')
        if 'request_extras' in data and 'request_extras' in card_meta:
            require(data['request_extras'] == card_meta['request_extras'], 'different reasoning controls')
    require(summary.get('end_rule') in ('latency', 'preempt', 'error', 'saturated', 'max'),
            'supplemental run has no terminal boundary')
    with (path / ('rates.csv' if arrival == 'open' else 'steps.csv')).open() as stream:
        csv_rows = list(csv.DictReader(stream))
    steps = sorted((path / 'steps').glob('*/step_meta.json'))
    require(steps and len(steps) == len(csv_rows) == summary.get('n_steps'), 'missing supplemental step evidence')
    for step in steps:
        data = read(step)
        require(data.get('complete') is True, 'incomplete supplemental step')
        records = jsonl(step.with_name('records.jsonl'))
        require(data.get('n_done') == len(records), 'supplemental step record count mismatch')
        require(data.get('n_requests') == len(records) or data.get('warmup', {}).get('errors', 0) > 0,
                'supplemental step omitted requests')
        require(all(row.get('question_id') in ids for row in records), 'supplemental step uses unknown questions')
        require(jsonl(step.with_name('metrics.jsonl')), 'missing supplemental metrics')
    return str(path)


def verify(results_root, eval_file, confirmed_picks=None):
    root, evaluation = Path(results_root), Path(eval_file)
    result = {'complete': False, 'missing': [], 'quality_issues': [], 'evidence': {
        'standalone_baselines': 0, 'core_greedy_configs': 0, 'greedy_runs': {}, 'card_runs': {}, 'stress_extra': {}}}
    missing, evidence = result['missing'], result['evidence']
    try:
        questions = jsonl(evaluation)
        ids = {row['id'] for row in questions}
        require(len(questions) == len(ids) == 72, 'expected 72 unique eval questions')
        digest = hashlib.sha256(evaluation.read_bytes()).hexdigest()
        evidence['eval_sha256'] = digest
        core = {f'{key}.{level}.mtp0' for key in CORE_KEYS for level in LEVELS}
        required = set(BASELINES) | core | {f'nemo74b-iq2-base.{level}.dfl0' for level in LEVELS}
        for cid in sorted(required):
            found, failures = find_run(root, cid, 'greedy', ids, digest)
            if found is None:
                missing.append({'config_id': cid, 'kind': 'greedy', 'reason': 'no verified full run', 'attempts': failures})
                continue
            _, run = found
            evidence['greedy_runs'][cid] = run
            if any(run[key] for key in ('request_errors', 'nonterminal_answers', 'empty_answers')):
                result['quality_issues'].append({'config_id': cid, **run})
        evidence['standalone_baselines'] = sum(cid in evidence['greedy_runs'] for cid in BASELINES)
        evidence['core_greedy_configs'] = sum(cid in evidence['greedy_runs'] for cid in core)
        if confirmed_picks is None:
            confirmed_picks = read(root / 'confirmation_manifest.json')
        if isinstance(confirmed_picks, dict):
            confirmed_picks = confirmed_picks['launches']
        require(isinstance(confirmed_picks, (list, tuple)), 'confirmed picks must be manifest launches')
        provenance = read(root / 'sampling_provenance.json') if confirmed_picks else {}
        for item in confirmed_picks:
            key, depth = item['key'], item['k']
            require(key in CORE_KEYS and type(depth) is int and depth in range(4), 'invalid confirmed checkpoint/depth')
            require(isinstance(item.get('levels'), (list, tuple)) and item['levels'],
                    'confirmed launch must name at least one reasoning level')
            for level in item['levels']:
                require(level in LEVELS, 'invalid confirmed reasoning level')
                cid = f'{key}.{level}.mtp{depth}'
                params = provenance['models'][key.split('-')[0]]['sampling_params']
                found, failures = find_run(root, cid, 'card', ids, digest, params)
                if found is None:
                    missing.append({'config_id': cid, 'kind': 'card', 'reason': 'no verified three-seed run', 'attempts': failures})
                    continue
                card_meta, run = found
                evidence['card_runs'][cid] = run
                evidence['stress_extra'][cid] = {}
                for arrival, context in (('open', None), ('closed', 2048), ('closed', 8192)):
                    label = f'{arrival}-{context or "retrieved"}'
                    failures = []
                    for path in candidates(root, 'stress_extra', cid, '*'):
                        try:
                            evidence['stress_extra'][cid][label] = check_stress(path, cid, arrival, context, ids, digest, card_meta)
                            break
                        except (OSError, ValueError, TypeError, KeyError) as error:
                            failures.append({'run': str(path), 'reason': str(error)})
                    else:
                        missing.append({'config_id': cid, 'kind': 'stress_extra', 'workload': label,
                                        'reason': 'no verified complete supplemental workload', 'attempts': failures})
    except (OSError, ValueError, TypeError, KeyError) as error:
        missing.append({'kind': 'verification_input', 'reason': str(error)})
    result['complete'] = not missing
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--eval-file', type=Path, required=True)
    parser.add_argument('--confirmed-picks', type=Path, help='JSON manifest or list; an empty list checks baselines only')
    parser.add_argument('--json', type=Path, help='also save the verdict as JSON')
    args = parser.parse_args()
    try:
        picks = read(args.confirmed_picks) if args.confirmed_picks else None
        result = verify(args.results, args.eval_file, picks)
    except (OSError, ValueError) as error:
        result = {'complete': False, 'missing': [{'kind': 'verification_input', 'reason': str(error)}],
                  'quality_issues': [], 'evidence': {}}
    rendered = json.dumps(result, indent=2) + '\n'
    if args.json:
        args.json.write_text(rendered)
    print(rendered, end='')
    return 0 if result['complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
