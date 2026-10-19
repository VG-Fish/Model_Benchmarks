"""Archive original grades before applying the installed rule grader to saved runs.

No generation, model loading, scheduler calls, or changes to records/run metadata.
The per-run history and transaction receipt make interrupted upgrades resumable.
"""
from datetime import datetime, timezone
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

ARCHIVED_FILES = ('grades.jsonl', 'grades_meta.json', 'summary.json')
RAW_FILES = ('records.jsonl', 'run_meta.json')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw_hashes(run):
    return {name: sha(run / name) for name in RAW_FILES}


def write_atomic(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(data, digest):
    keys = (('eval_sha256', digest), ('eval_sha256_16', digest[:16]))
    require(any(data.get(key) for key, _ in keys), 'missing eval fingerprint')
    for key, expected in keys:
        if key in data:
            require(data[key] == expected, f'{key} mismatch: refusing another eval set')
    require(not data.get('eval_sha256_mismatch'), 'prior grade reports an eval mismatch')


def archive(run, version, target_version, digest, before):
    require(re.fullmatch(r'[A-Za-z0-9_.+-]{1,80}', version) and version not in ('.', '..'),
            'unsafe old rules version for history path')
    history = run / 'grading_history'
    destination = history / version
    if destination.exists():
        manifest = read(destination / 'archive_manifest.json')
        require(manifest['raw_sha256'] == before and manifest['eval_sha256'] == digest,
                'existing grading history belongs to different raw records/eval')
        for name in ARCHIVED_FILES:
            require(sha(destination / name) == manifest['files_sha256'][name],
                    f'original grading history was modified: {name}')
        return destination
    staging = Path(tempfile.mkdtemp(prefix=f'.{version}-', dir=history))
    try:
        for name in ARCHIVED_FILES:
            shutil.copyfile(run / name, staging / name)
        write_atomic(staging / 'archive_manifest.json', {
            'archived_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'old_rules_version': version, 'upgrade_target': target_version, 'eval_sha256': digest,
            'raw_sha256': before, 'files_sha256': {name: sha(staging / name) for name in ARCHIVED_FILES},
        })
        staging.replace(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return destination


def upgrade(results_root, eval_file):
    source = Path(os.environ.get('SWEEP_ROOT', Path(__file__).resolve().parents[2])).resolve()
    sys.path.insert(0, str(source))
    from sweep import grade
    from sweep.summarize_run import summarize

    root, evaluation = Path(results_root).resolve(), Path(eval_file).resolve()
    version = grade.RULES_VERSION
    digest = sha(evaluation)
    result = {'rules_version': version, 'eval_sha256': digest, 'grade_module': grade.__file__,
              'updated': [], 'already_current': [], 'incomplete': [], 'pending': [], 'errors': []}
    # Scan the physical experiment run tree once; core/runs contains aliases to it.
    for meta_path in sorted((root / 'runs').glob('*/*/run_meta.json')):
        run = meta_path.parent
        before = None
        try:
            meta = read(meta_path)
            if (meta.get('complete') is not True or not any(meta.get(key) for key in
                    ('end', 'end_utc', 'ended', 'end_time', 'finished'))):
                result['incomplete'].append(str(run))
                continue
            if not all((run / name).is_file() for name in ('grades.jsonl', 'grades_meta.json')):
                result['pending'].append(str(run))
                continue
            old = read(run / 'grades_meta.json')
            fingerprint(meta, digest)
            fingerprint(old, digest)
            require(not meta.get('judge') and not old.get('judge'), 'judge-enabled grades are outside this upgrade')
            transaction_path = run / 'grading_history/upgrade_state.json'
            transaction = read(transaction_path) if transaction_path.exists() else {}
            recovering = transaction.get('state') == 'pending' and transaction.get('new_rules_version') == version
            if old.get('rules_version') == version and not recovering:
                result['already_current'].append(str(run))
                continue
            if not (run / 'summary.json').is_file() and not recovering:
                result['pending'].append(str(run))
                continue
            before = raw_hashes(run)
            history = run / 'grading_history'
            history.mkdir(exist_ok=True)
            with (history / '.upgrade.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                # Recheck after acquiring the lock in case another upgrader just finished.
                old = read(run / 'grades_meta.json')
                transaction = read(transaction_path) if transaction_path.exists() else {}
                recovering = transaction.get('state') == 'pending' and transaction.get('new_rules_version') == version
                if old.get('rules_version') == version and not recovering:
                    result['already_current'].append(str(run))
                    continue
                fingerprint(read(meta_path), digest)
                fingerprint(old, digest)
                require(not old.get('judge') and not read(meta_path).get('judge'), 'judge mode changed during upgrade')
                require(raw_hashes(run) == before, 'raw records/meta changed while acquiring upgrade lock')
                if old.get('rules_version') == version:
                    require(transaction['raw_sha256_before'] == before, 'recovery raw hashes differ')
                    row = dict(transaction)
                    row['action'] = 'recovered_summary'
                    graded = old
                else:
                    old_version = str(old.get('rules_version') or 'unversioned')
                    destination = archive(run, old_version, version, digest, before)
                    row = {'run': str(run), 'archive': str(destination), 'old_rules_version': old_version,
                           'new_rules_version': version, 'old_pass': old.get('n_pass'),
                           'raw_sha256_before': before, 'state': 'pending', 'action': 'regraded'}
                    write_atomic(transaction_path, row)
                    # grade_run preserves the raw generation files and enforces judge-off consistency.
                    graded = grade.grade_run(run, eval_path=evaluation)
                summarize(run, do_grade=False)
                after = raw_hashes(run)
                require(after == before, 'raw records/meta changed during grade upgrade')
                require(sha(evaluation) == digest, 'eval dataset changed during upgrade')
                row.update(state='complete', new_pass=graded['n_pass'], raw_sha256_after=after,
                           completed_at_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'))
                row['pass_delta'] = (row['new_pass'] - row['old_pass']) if type(row.get('old_pass')) is int else None
                write_atomic(transaction_path, row)
                result['updated'].append(row)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
            row = {'run': str(run), 'error': f'{type(error).__name__}: {error}'}
            if before is not None:
                row['raw_sha256_before'] = before
                row['raw_sha256_after'] = raw_hashes(run)
            result['errors'].append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--eval-file', type=Path, required=True)
    parser.add_argument('--json', type=Path, help='also save the upgrade receipt as JSON')
    args = parser.parse_args()
    result = upgrade(args.results, args.eval_file)
    rendered = json.dumps(result, indent=2) + '\n'
    if args.json:
        write_atomic(args.json, result)
    print(rendered, end='')
    return int(bool(result['errors']))


if __name__ == '__main__':
    raise SystemExit(main())
