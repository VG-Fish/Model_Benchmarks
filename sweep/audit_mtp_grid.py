"""Audit saved GB10 MTP agreement and capacity evidence without inference or mutations.

Only --output is written. Exit 0: complete and verified; 2: pending data; 1: integrity failure.
The implementation is stdlib-only and independently checks records rather than trusting gates.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

CORE_KEYS = ('ornith9b-bf16-base', 'ornith9b-nvfp4-base', 'swift27b-bf16-base',
             'swift27b-nvfp4-base-ukisai', 'q36a3b-nvfp4-base')
LEVELS = ('off', 'low', 'medium', 'high')


def _json(path):
    return json.loads(path.read_text())


def _records(path):
    data = path.read_bytes()
    return [json.loads(x) for x in data.splitlines() if x.strip()], hashlib.sha256(data).hexdigest()


def _check(condition, message, errors):
    if not condition:
        errors.append(message)


def _p90(values):
    xs = sorted(x for x in values if isinstance(x, (int, float)) and math.isfinite(x))
    if not xs:
        return None
    p = (len(xs)-1)*0.9
    lo = int(p)
    return xs[lo]+(xs[min(lo+1, len(xs)-1)]-xs[lo])*(p-lo)


def _close(left, right):
    return left is right if left is None or right is None else abs(float(left)-float(right)) <= 0.000051


def _flag(flags, name):
    try:
        return flags[flags.index(name)+1]
    except (ValueError, IndexError):
        return None


def _runtime(meta, depth):
    flags = meta.get('served_flags') or []
    spec = json.loads(_flag(flags, '--speculative-config') or '{}')
    identity = {'engine': 'vLLM', 'version': meta.get('vllm_version'),
                'checkpoint_path': meta.get('checkpoint_path'),
                'kv_bytes': _flag(flags, '--kv-cache-memory-bytes'),
                'prefix_cache_disabled': '--no-enable-prefix-caching' in flags,
                'speculative_depth': spec.get('num_speculative_tokens', 0),
                'kv_dtype': _flag(flags, '--kv-cache-dtype') or 'auto'}
    valid = (identity['version'] == '0.30.0' and identity['checkpoint_path'] is not None
             and bool(flags) and flags[0] == identity['checkpoint_path']
             and identity['kv_bytes'] == '32G' and identity['prefix_cache_disabled']
             and identity['kv_dtype'] == 'auto'
             and identity['speculative_depth'] == depth
             and (depth == 0 or spec.get('method') == 'mtp'))
    return identity, valid


def _agreement(path, cid, expected, fingerprint, depth):
    out = {'path': str(path) if path else None, 'complete': False, 'integrity_errors': [],
           'invalid_responses': [], 'eligible': False, 'runtime_compatible': False}
    if path is None:
        return out, {}, {}
    errors = out['integrity_errors']
    meta = _json(path/'run_meta.json')
    rows, digest = _records(path/'records.jsonl')
    summary = _json(path/'summary.json')
    pairs = [(x.get('question_id'), x.get('seed')) for x in rows]
    idx = dict(zip(pairs, rows))
    out.update(records=len(rows), unique_questions=len(idx), records_sha256=digest,
               meta_complete=meta.get('complete'), job_id=meta.get('job_id'), node=meta.get('node'))
    _check(len(rows) == len(idx) == 50 and set(idx) == expected,
           'agreement requires exactly the 50 expected unique question/seed pairs', errors)
    _check(meta.get('config_id') == cid and meta.get('kind') == 'mtpcheck'
           and meta.get('level') == cid.split('.')[1] and meta.get('k') == depth
           and meta.get('ckpt_key') == cid.split('.')[0] and meta.get('option') is None,
           'agreement configuration identity mismatch', errors)
    _check(meta.get('sampling') == 'greedy' and meta.get('concurrency') == 8
           and meta.get('sampling_params', {}).get('temperature') == 0,
           'agreement must use greedy decoding at concurrency 8', errors)
    _check((meta.get('eval_sha256') or meta.get('eval_sha256_16')) in (fingerprint, fingerprint[:16]),
           'agreement dataset fingerprint mismatch', errors)
    request_errors = sum(bool(x.get('error')) for x in rows)
    _check(meta.get('n_errors') == summary.get('n_errors') == request_errors,
           'agreement request-error counts disagree', errors)
    _check(meta.get('n_questions') == meta.get('n_requests') == meta.get('n_done') == summary.get('n') == 50,
           'agreement metadata record counts disagree', errors)
    runtime, runtime_ok = _runtime(meta, depth)
    out['runtime'], out['runtime_compatible'] = runtime, runtime_ok
    _check(runtime_ok, 'agreement runtime flags do not match the fixed core profile', errors)
    for row in rows:
        reason = ('request_error' if row.get('error') else
                  'nonterminal_answer' if row.get('finish_reason') != 'stop' else
                  'empty_answer' if not (row.get('answer_text') or '').strip() else None)
        if reason:
            out['invalid_responses'].append({'question_id': row.get('question_id'),
                                             'seed': row.get('seed'), 'reason': reason})
    p90 = _p90(x.get('total_s') for x in rows if not x.get('error'))
    out['p90_total_s'] = p90
    _check(_close(summary.get('p90_total_s'), p90), 'agreement p90 differs from raw records', errors)
    out['complete'] = meta.get('complete') is True and not errors
    return out, idx, meta


def _capacity(path, cid, ordered_ids, fingerprint, depth):
    out = {'path': str(path) if path else None, 'complete': False, 'integrity_errors': [], 'steps': []}
    if path is None:
        return out
    errors = out['integrity_errors']
    meta, summary = _json(path/'run_meta.json'), _json(path/'summary.json')
    with (path/'steps.csv').open() as f:
        steps = list(csv.DictReader(f))
    _check(meta.get('config_id') == cid and meta.get('k') == depth
           and meta.get('level') == cid.split('.')[1] and meta.get('ckpt_key') == cid.split('.')[0],
           'capacity configuration identity mismatch', errors)
    _check(meta.get('arrival') == 'closed' and meta.get('context_tokens') is None
           and meta.get('questions_per_student') == 2 and summary.get('latency_target_s') == 30,
           'capacity measurement protocol mismatch', errors)
    _check((meta.get('eval_sha256') or meta.get('eval_sha256_16')) in (fingerprint, fingerprint[:16]),
           'capacity dataset fingerprint mismatch', errors)
    runtime, runtime_ok = _runtime(meta, depth)
    out['runtime'] = runtime
    _check(runtime_ok, 'capacity runtime flags do not match the fixed core profile', errors)
    _check(len(steps) == summary.get('n_steps') and bool(steps), 'capacity step count mismatch', errors)
    passing = []
    for i, step in enumerate(steps, 1):
        students = int(step['students'])
        sp = path/'steps'/f'{i:03d}-students{students}'
        sm = _json(sp/'step_meta.json')
        rows, digest = _records(sp/'records.jsonl')
        pairs = [(x.get('student_id'), x.get('student_question')) for x in rows]
        expected = {(s, q) for s in range(students) for q in range(2)}
        _check(len(rows) == len(set(pairs)) == 2*students and set(pairs) == expected,
               f'step {i}: missing or duplicate student/question requests', errors)
        _check(sm.get('complete') is True and sm.get('n_requests') == sm.get('n_done') == len(rows)
               and sm.get('students') == students, f'step {i}: incomplete metadata', errors)
        _check(all(x.get('concurrency') == students and x.get('question_id') ==
                   ordered_ids[(x['student_id']+students*x['student_question']) % 50] for x in rows),
               f'step {i}: request identity or concurrency mismatch', errors)
        n_errors = sum(bool(x.get('error')) for x in rows)
        _check(sm.get('n_errors') == int(step['errors']) == n_errors,
               f'step {i}: error counts disagree', errors)
        p90 = _p90(x.get('total_s') for x in rows if not x.get('error'))
        csv_p90 = float(step['p90_total']) if step.get('p90_total') else None
        _check(_close(csv_p90, p90), f'step {i}: p90 differs from raw records', errors)
        preemptions = int(step.get('preemptions') or 0)
        rule = ('error' if n_errors or n_errors == len(rows) else 'preempt' if preemptions
                else 'latency' if p90 is not None and p90 > 30 else None)
        passed = step['passed'].lower() in ('1', 'true')
        _check(passed == (rule is None) and (step.get('fail_rule') or None) == rule,
               f'step {i}: passing/failure rule differs from raw measurements', errors)
        if passed:
            passing.append(students)
        out['steps'].append({'students': students, 'n_records': len(rows), 'errors': n_errors,
                             'passed': passed, 'fail_rule': rule, 'p90_total_s': p90,
                             'records_sha256': digest})
    maximum = max(passing, default=0)
    _check(summary.get('max_students') == maximum, 'capacity maximum disagrees with passing steps', errors)
    end_rule = summary.get('end_rule')
    _check(end_rule in ('latency', 'error', 'preempt', 'saturated', 'max'), 'invalid capacity stop rule', errors)
    if end_rule in ('latency', 'error', 'preempt'):
        bound = summary.get('min_fail_students')
        _check(bound == maximum+1 and any(int(x['students']) == bound and x['fail_rule'] == end_rule for x in steps),
               'capacity failing boundary is missing or inconsistent', errors)
    else:
        _check(bool(steps) and steps[-1]['passed'].lower() in ('1', 'true'),
               'capacity saturation/max stop requires a passing final step', errors)
    out.update(max_students=maximum, end_rule=end_rule, job_id=meta.get('job_id'),
               complete=meta.get('complete') is True and not errors)
    return out


def _latest(root, pattern):
    candidates = sorted(root.glob(pattern))
    return candidates[-1].parent if candidates else None


def audit_grid(results_root, eval_file, *, keys=CORE_KEYS):
    root, ep = Path(results_root), Path(eval_file)
    raw = ep.read_bytes()
    ids = [json.loads(x)['id'] for x in raw.splitlines() if x.strip()][:50]
    if len(ids) != 50 or len(set(ids)) != 50:
        raise ValueError('audit requires at least 50 unique eval questions')
    fingerprint = hashlib.sha256(raw).hexdigest()
    expected = {(qid, 0) for qid in ids}
    configurations, selections, all_errors = [], [], []
    for ckpt in keys:
        saved_path = root/f'mtp_best_{ckpt}.json'
        saved = _json(saved_path).get(ckpt, {}) if saved_path.exists() else {}
        for level in LEVELS:
            reference, refmeta, eligible = {}, {}, {}
            level_rows = []
            for depth in range(4):
                cid = f'{ckpt}.{level}.mtp{depth}'
                row = {'config_id': cid, 'ckpt_key': ckpt, 'level': level, 'k': depth}
                ap = _latest(root/'runs'/cid, 'mtpcheck-*/run_meta.json')
                try:
                    agreement, records, meta = _agreement(ap, cid, expected, fingerprint, depth)
                except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                    agreement, records, meta = {'path':str(ap),'complete':False,'eligible':False,
                        'integrity_errors':[f'{type(exc).__name__}: {exc}']}, {}, {}
                if depth == 0:
                    reference, refmeta = records, meta
                comparable = reference and agreement.get('runtime_compatible') and all(
                    meta.get(f) == refmeta.get(f) for f in ('sampling_params','budget_tokens','cap_tokens',
                        'max_model_len','answer_max_tokens','request_extras','checkpoint_path','vllm_version'))
                agreement['runtime_compatible'] = bool(comparable)
                invalid = {(x['question_id'],x['seed']) for x in agreement.get('invalid_responses', [])}
                valid_keys = [q for q in records if q in reference and q not in invalid and
                              not reference[q].get('error') and reference[q].get('finish_reason') == 'stop'
                              and (reference[q].get('answer_text') or '').strip()]
                matches = sum(records[q]['answer_text'] == reference[q]['answer_text'] for q in valid_keys)
                agreement.update(n_compared=len(valid_keys), n_matching=matches,
                    exact_match_vs_mtp0=matches/len(valid_keys) if valid_keys else None,
                    eligible=bool(agreement.get('complete') and comparable and len(valid_keys)==matches==50
                                  and agreement.get('p90_total_s') is not None))
                if agreement['eligible']:
                    eligible[depth] = agreement['p90_total_s']
                sp = _latest(root/'stress'/cid, '*/run_meta.json')
                try:
                    capacity = _capacity(sp, cid, ids, fingerprint, depth)
                    if capacity.get('complete') and capacity.get('runtime') != agreement.get('runtime'):
                        capacity['integrity_errors'].append('capacity runtime/checkpoint differs from agreement evidence')
                        capacity['complete'] = False
                except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                    capacity = {'path':str(sp),'complete':False,'integrity_errors':[f'{type(exc).__name__}: {exc}']}
                row.update(agreement=agreement, capacity=capacity)
                configurations.append(row)
                level_rows.append(row)
                all_errors.extend(f'{cid}: {x}' for part in (agreement, capacity) for x in part['integrity_errors'])
            best = min(eligible, key=lambda k:(eligible[k], k)) if eligible else None
            selection = saved.get(level)
            pending = not all(x['agreement']['complete'] for x in level_rows)
            errors = []
            if selection:
                _check(selection.get('min_match') == 1.0, 'saved selection weakens exact agreement', errors)
                _check(selection.get('best_k') == best, 'saved best_k differs from strict recomputation', errors)
                for row in level_rows:
                    a, depth = row['agreement'], row['k']
                    if not a['complete']:
                        continue
                    old = selection.get('depths', {}).get(str(depth), {})
                    _check(old.get('eligible') == a['eligible'], f'depth {depth}: saved eligibility mismatch', errors)
                    _check(_close(old.get('exact_match_vs_mtp0'), a['exact_match_vs_mtp0']),
                           f'depth {depth}: saved exact-match fraction mismatch', errors)
            elif not pending:
                errors.append('saved best-depth selection missing after complete agreement grid')
            all_errors.extend(f'{ckpt}.{level}: {x}' for x in errors)
            selections.append({'ckpt_key':ckpt,'level':level,'recomputed_best_k':best,
                               'saved_best_k':selection.get('best_k') if selection else None,
                               'saved_selection_valid':not errors if selection else None,
                               'provisional':pending,'integrity_errors':errors})
    missing = [x['config_id'] for x in configurations if not x['agreement']['complete'] or not x['capacity']['complete']]
    return {'schema_version':1,'generated_utc':datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'results_root':str(root),'eval_sha256':fingerprint,'agreement_questions_per_configuration':50,
            'expected_configurations':len(keys)*16,'agreement_complete':sum(x['agreement']['complete'] for x in configurations),
            'capacity_complete':sum(x['capacity']['complete'] for x in configurations),
            'selection_groups_expected':len(keys)*4,
            'selection_groups_verified':sum(x['saved_selection_valid'] is True and not x['provisional'] for x in selections),
            'status':'integrity_failures' if all_errors else 'incomplete' if missing else 'complete',
            'missing_configurations':missing,'integrity_errors':all_errors,
            'configurations':configurations,'selections':selections,
            'interpretation':'Completed disagreement/invalid-response checks and error-limited capacity ramps are preserved benchmark outcomes. Only exact, compatible, error-free 50/50 agreement can qualify a depth. Best choices remain provisional while a depth is pending.'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--eval-file', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ckpt', action='append')
    args = parser.parse_args(argv)
    report = audit_grid(args.results, args.eval_file, keys=args.ckpt or CORE_KEYS)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix+'.tmp')
    temporary.write_text(json.dumps(report, indent=2)+'\n')
    temporary.replace(args.output)
    print(json.dumps({k:report[k] for k in ('status','expected_configurations','agreement_complete','capacity_complete','missing_configurations')}))
    return {'complete':0,'incomplete':2,'integrity_failures':1}[report['status']]


if __name__ == '__main__':
    raise SystemExit(main())
