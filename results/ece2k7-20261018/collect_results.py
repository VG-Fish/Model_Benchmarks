"""Download experiment artifacts through temporary staging and retain newer local files.

This collector never uploads, schedules jobs, loads models or touches project source/weights.
It rebuilds local report aliases and verifies terminal remote results before stopping.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import threading

REMOTE_ROOT = '/home/gopal21/AI_ECE_Tutor/Model_Benchmarks/results/ece2k7-20261018'
WEIGHT_SUFFIXES = {'.safetensors', '.gguf', '.bin', '.pt', '.pth', '.ckpt', '.onnx'}
PROTECTED = {'frontier.csv', 'collector_status.json', '.collector.lock', 'collector.log',
             'local_completion_verification.json', 'local_mtp_grid_validation.json',
             'local_mtp_grid_validation.json.pending'}
SKIP_TOP = {'source', 'checkpoints', 'weights', '.git'}


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def write_status(path, value):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def copy_newer_regular_files(staging, local_root):
    staging, local_root = Path(staging).resolve(), Path(local_root).resolve()
    counts = {'copied': 0, 'preserved_newer_local': 0, 'skipped': 0}
    for directory, names, files in os.walk(staging, followlinks=False):
        here = Path(directory)
        relative_dir = here.relative_to(staging)
        names[:] = [name for name in names if not (here / name).is_symlink()
                    and name != '__pycache__' and not (relative_dir == Path('.') and name in SKIP_TOP)]
        for name in files:
            source = here / name
            relative = source.relative_to(staging)
            if (str(relative) in PROTECTED or source.suffix.lower() in WEIGHT_SUFFIXES
                    or source.is_symlink() or not stat.S_ISREG(source.stat().st_mode)):
                counts['skipped'] += 1
                continue
            destination = local_root / relative
            if destination.is_symlink() or not destination.resolve().is_relative_to(local_root):
                counts['skipped'] += 1
                continue
            if destination.exists() and source.stat().st_mtime_ns <= destination.stat().st_mtime_ns:
                counts['preserved_newer_local'] += 1
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            counts['copied'] += 1
    return counts


def checked(command, *, cwd=None, timeout=900):
    result = subprocess.run(command, cwd=cwd, stdin=subprocess.DEVNULL, text=True,
                            capture_output=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f'command failed ({result.returncode}): {command!r}\n{result.stderr[-2000:]}')
    return result.stdout


def pull(args):
    args.staging.mkdir(parents=True, exist_ok=True)
    ssh = ['ssh', '-o', 'BatchMode=yes', '-o', 'LogLevel=ERROR', '-o', 'ConnectTimeout=20',
           '-o', 'ServerAliveInterval=30', '-o', 'ControlMaster=auto',
           '-o', f'ControlPath={Path.home()}/.ssh/cm-%r@%h:%p', '-o', 'ControlPersist=15m']
    command = [str(args.rsync), '-az', '--no-owner', '--no-group', '--no-perms', '--omit-dir-times',
               '--no-devices', '--no-specials', '--delay-updates', '--delete-delay',
               '-e', shlex.join(ssh)]
    for name in sorted(PROTECTED | SKIP_TOP | {'__pycache__'}):
        command += ['--exclude', '/' + name if name in PROTECTED | SKIP_TOP else name]
    for suffix in sorted(WEIGHT_SUFFIXES):
        command += ['--exclude', '*' + suffix]
    command += ['rowdy:' + args.remote_root.rstrip('/') + '/', str(args.staging) + '/']
    checked(command, cwd=args.repo_root)
    counts = copy_newer_regular_files(args.staging, args.local_root)
    # Read only this experiment journal; no remote scripts or state are written.
    remote = json.loads(checked([str(args.rsh), 'cat -- ' + shlex.quote(args.remote_root.rstrip('/') + '/finalization.json')],
                                cwd=args.repo_root, timeout=90))
    checked([sys.executable, str(args.local_root / 'report_results.py'), '--results', str(args.local_root),
             '--eval-file', str(args.repo_root / 'evals/ece2k7.jsonl')], cwd=args.repo_root)
    verification = None
    if remote.get('status') in ('complete', 'complete_with_failures', 'needs_review'):
        output = args.local_root / 'local_completion_verification.json'
        result = subprocess.run([sys.executable, str(args.local_root / 'verify_completion.py'),
            '--results', str(args.local_root), '--eval-file', str(args.repo_root / 'evals/ece2k7.jsonl'),
            '--confirmed-picks', str(args.local_root / 'confirmation_manifest.json'), '--json', str(output)],
            cwd=args.repo_root, stdin=subprocess.DEVNULL, text=True, capture_output=True, timeout=120)
        if result.returncode not in (0, 1) or not output.is_file():
            raise RuntimeError('local completion verifier failed: ' + result.stderr[-2000:])
        verification = json.loads(output.read_text())
        audit_output = args.local_root / 'local_mtp_grid_validation.json'
        pending = audit_output.with_suffix('.json.pending')
        pending.unlink(missing_ok=True)
        audit = subprocess.run([sys.executable, '-m', 'sweep.audit_mtp_grid',
            '--results', str(args.local_root), '--eval-file', str(args.repo_root / 'evals/ece2k7.jsonl'),
            '--output', str(pending)], cwd=args.repo_root, stdin=subprocess.DEVNULL,
            text=True, capture_output=True, timeout=120)
        if audit.returncode not in (0, 1, 2) or not pending.is_file():
            raise RuntimeError('local MTP-grid audit failed: ' + audit.stderr[-2000:])
        grid = json.loads(pending.read_text())
        expected_status = {0: 'complete', 1: 'integrity_failures', 2: 'incomplete'}[audit.returncode]
        if grid.get('status') != expected_status:
            raise RuntimeError('local MTP-grid audit returned inconsistent exit/status')
        pending.replace(audit_output)
        verification['mtp_grid'] = {key: grid.get(key) for key in
            ('status', 'expected_configurations', 'agreement_complete', 'capacity_complete')}
        verification['mtp_grid']['artifact'] = audit_output.name
        if grid['status'] != 'complete':
            verification['complete'] = False
            verification['missing'].append({'kind': 'mtp_grid', 'reason': grid['status'],
                                            'artifact': audit_output.name})
        write_status(output, verification)
    return counts, remote, verification


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    experiment = Path(__file__).resolve().parent
    parser.add_argument('--local-root', type=Path, default=experiment)
    parser.add_argument('--repo-root', type=Path, default=experiment.parents[1])
    parser.add_argument('--staging', type=Path, default=Path('/private/tmp/gb10-ece2k7-download'))
    parser.add_argument('--remote-root', default=REMOTE_ROOT)
    parser.add_argument('--rsh', type=Path)
    parser.add_argument('--rsync', default='rsync')
    parser.add_argument('--poll-seconds', type=float, default=180)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    args.local_root, args.repo_root, args.staging = (path.resolve() for path in
                                                   (args.local_root, args.repo_root, args.staging))
    args.rsh = args.rsh.resolve() if args.rsh else args.repo_root / 'rsh'
    if args.poll_seconds <= 0 or args.staging == args.local_root or args.staging.is_relative_to(args.local_root):
        parser.error('positive poll interval and staging outside the local experiment are required')
    args.local_root.mkdir(parents=True, exist_ok=True)
    lock = (args.local_root / '.collector.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print('collector already running; existing status preserved', file=sys.stderr)
        lock.close()
        return 3
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    status_file = args.local_root / 'collector_status.json'
    try:
        status = json.loads(status_file.read_text()) if status_file.exists() else {}
    except (OSError, ValueError):
        status = {}
    status.update(collector_pid=os.getpid(), started_utc=now(), poll_seconds=args.poll_seconds,
                  staging=str(args.staging), remote_root=args.remote_root, state='starting')
    status.setdefault('successful_pulls', 0)
    status.setdefault('failed_pulls', 0)
    write_status(status_file, status)
    try:
        while not stop.is_set():
            status.update(state='pulling', last_attempt_utc=now())
            write_status(status_file, status)
            try:
                counts, remote, verification = pull(args)
                status.update(successful_pulls=status['successful_pulls'] + 1, last_success_utc=now(),
                              last_error=None, last_copy=counts, remote_status=remote.get('status'),
                              remote_updated_utc=remote.get('updated_utc'))
                if verification is not None:
                    status.update(verification_complete=verification['complete'],
                                  verification_missing=len(verification['missing']),
                                  mtp_grid_status=verification['mtp_grid']['status'])
                if remote.get('status') in ('complete', 'complete_with_failures'):
                    status['state'] = 'finished' if verification and verification['complete'] else 'waiting_for_valid_local_completion'
                elif remote.get('status') == 'needs_review':
                    status['state'] = 'waiting_for_remote_review'
                else:
                    status['state'] = 'collected_once' if args.once else 'waiting'
                write_status(status_file, status)
                print(json.dumps({key: status.get(key) for key in
                      ('collector_pid', 'state', 'successful_pulls', 'remote_status', 'last_copy', 'verification_complete')}), flush=True)
                if args.once or status['state'] == 'finished':
                    return 0
            except (OSError, ValueError, KeyError, RuntimeError, subprocess.TimeoutExpired) as error:
                status.update(state='retrying', failed_pulls=status['failed_pulls'] + 1,
                              last_error=f'{type(error).__name__}: {error}', last_failure_utc=now())
                write_status(status_file, status)
                print(json.dumps({'state': 'retrying', 'error': status['last_error']}), flush=True)
                if args.once:
                    return 1
            stop.wait(args.poll_seconds)
        status.update(state='stopped', stopped_utc=now())
        write_status(status_file, status)
        return 0
    finally:
        lock.close()


if __name__ == '__main__':
    raise SystemExit(main())
