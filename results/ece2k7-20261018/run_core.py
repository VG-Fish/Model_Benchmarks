"""Durable per-lane execution of existing GB10 sweep commands; run on Rowdy."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

SOURCE = Path('/scratch/rowdy/gopal21/gb10_sweep/evals/ece2k7-20261018/source')
RESULTS = Path('/home/gopal21/AI_ECE_Tutor/Model_Benchmarks/results/ece2k7-20261018')
CHECKPOINTS = Path('/scratch/rowdy/gopal21/gb10_sweep/evals/ece2k7-20261018/checkpoints')
LEVELS = 'off,low,medium,high'
TERMINAL = {'COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY',
            'NODE_FAIL', 'PREEMPTED', 'BOOT_FAIL', 'DEADLINE', 'REVOKED'}


def wait_for_job(job, *, env=None, poll_interval=20):
    """A completed job can disappear from squeue with exit 1; confirm it through sacct."""
    while True:
        try:
            result = subprocess.run(['squeue', '-h', '-j', str(job), '-o', '%i'],
                text=True, capture_output=True, env=env, timeout=60)
        except subprocess.TimeoutExpired:
            time.sleep(poll_interval)
            continue
        if ((result.returncode == 0 and not result.stdout.strip())
                or (result.returncode and 'invalid job id' in result.stderr.lower())):
            break
        time.sleep(poll_interval)
    for _ in range(6):
        try:
            result = subprocess.run(['sacct', '-n', '-X', '-j', str(job), '--format=State,ExitCode', '-P'],
                text=True, capture_output=True, env=env, timeout=60)
            rows = result.stdout.strip().splitlines() if result.returncode == 0 else []
        except subprocess.TimeoutExpired:
            rows = []
        if rows and rows[0].split('|')[0].split()[0].rstrip('+') in TERMINAL:
            return rows[0]
        time.sleep(min(poll_interval, 5))
    return 'ACCOUNTING_UNAVAILABLE|unknown'


def launch_identity(row):
    # The initial existing-zero row omitted levels; its one-item smoke omitted limit.
    # Both values are fixed by the preserved original controller's call sites.
    return (row.get('key'), int(row.get('k', 0)), row.get('kind'), row.get('levels', LEVELS),
            row.get('limit', 1 if row.get('kind') == 'smoke' else None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lane', required=True)
    parser.add_argument('--ckpt', action='append', required=True)
    parser.add_argument('--existing-zero', action='append', default=[], help='KEY=JOB already launched')
    parser.add_argument('--resume', action='store_true', help='reuse all persisted jobs; never repeat GPU work')
    args = parser.parse_args()
    os.chdir(SOURCE)
    env = {**os.environ, 'SWEEP_ROOT': str(SOURCE), 'SWEEP_CKPT_ROOT': str(CHECKPOINTS),
           'RESULTS_ROOT': str(RESULTS), 'BUDGETS': str(RESULTS/'budgets.json'),
           'SWEEP_JOB_PREFIX': f'ev-{args.lane}-', 'CONC': '8', 'STRESS': '1',
           'QUESTIONS_PER_STUDENT': '2', 'LATENCY_TARGET': '30', 'PYTHONUNBUFFERED': '1'}
    status_file = RESULTS/f'core_{args.lane}.json'
    if args.resume:
        state = json.loads(status_file.read_text())
        if state['lane'] != args.lane or set(state['keys']) != set(args.ckpt):
            raise ValueError('resume lane/checkpoint keys do not match the persisted journal')
        state.setdefault('resume_history', []).append({'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'pid': os.getpid(), 'previous_pid': state.get('controller_pid')})
    else:
        if status_file.exists():
            raise ValueError(f'{status_file} already exists; use --resume to preserve its GPU work')
        state = {'lane': args.lane, 'keys': args.ckpt, 'jobs': [], 'failures': []}
    state.update(status='running', controller_pid=os.getpid())
    existing = state.setdefault('existing_zero', {})
    existing.update(value.split('=', 1) for value in args.existing_zero)
    for row in state['jobs']:
        if row.get('kind') == 'pilot,mtpcheck,eval' and row.get('k') == 0 and 'levels' not in row:
            existing.setdefault(row['key'], row['job_id'])

    def save():
        state['updated_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        temp = status_file.with_suffix('.tmp')
        temp.write_text(json.dumps(state, indent=2)+'\n')
        temp.replace(status_file)

    def output(command):
        return subprocess.check_output(command, text=True, env=env).strip()

    def wait(job):
        return wait_for_job(job, env=env)

    def failure(row):
        if row not in state['failures']:
            state['failures'].append(row)
        save()

    def finish(row):
        current = row.get('state', '')
        terminal = current.split('|')[0].split()[0].rstrip('+') if current else ''
        if terminal not in TERMINAL:
            row['state'] = wait(row['job_id'])
            save()
        if not row['state'].startswith('COMPLETED|0:0'):
            failure(dict(row))
            return False
        return True

    def launch(key, k, kind, levels=LEVELS, limit=None):
        identity = (key, k, kind, levels, limit)
        prior = next((row for row in reversed(state['jobs']) if launch_identity(row) == identity), None)
        if prior:
            print(json.dumps({'reuse_job': prior['job_id'], 'key': key, 'k': k, 'kind': kind}), flush=True)
            return finish(prior)
        while True:
            queue = output(['squeue', '-u', env.get('USER', 'gopal21'), '-h', '-o', '%j']).splitlines()
            if len(queue) < 4 and not any(name.startswith(env['SWEEP_JOB_PREFIX']) for name in queue):
                break
            save()
            time.sleep(20)
        command = ['bash', 'sweep/submit.sh', '--parsable', '-J', f'ev-{args.lane}-{key}-k{k}',
                   '-t', '03:00:00', 'sweep/launch.sbatch', key, str(k), kind, levels, 'evals/ece2k7.jsonl']
        job_env = {**env, 'LIMIT': str(limit) if limit else ''}
        run = subprocess.run(command, env=job_env, text=True, capture_output=True)
        if run.returncode:
            failure({'key': key, 'k': k, 'kind': kind, 'submission_error': run.stderr[-2000:]})
            return False
        job = run.stdout.strip().split(';')[0]
        if not job.isdigit():
            raise ValueError(f'unexpected sbatch job id {job!r}')
        row = {'key': key, 'k': k, 'kind': kind, 'levels': levels, 'limit': limit, 'job_id': job, 'state': 'submitted'}
        state['jobs'].append(row)
        save()
        print(json.dumps(row), flush=True)
        return finish(row)

    save()
    ready = []
    # Finish baselines for the lane before spending time on extra draft depths.
    for key in state['keys']:
        if key in existing:
            job = existing[key]
            row = next((row for row in state['jobs'] if row['job_id'] == job), None)
            if row is None:
                row = {'key': key, 'k': 0, 'kind': 'pilot,mtpcheck,eval', 'job_id': job, 'state': 'existing'}
                state['jobs'].append(row)
                save()
            ok = finish(row)
            if ok:
                # Existing initial allocation omitted ramps; a tiny smoke pass keeps evals intact.
                ok = launch(key, 0, 'smoke', limit=1)
        else:
            kind = 'pilot,mtpcheck,eval' if key == 'q36a3b-nvfp4-base' else 'mtpcheck,eval'
            ok = launch(key, 0, kind)
        if ok:
            ready.append(key)
        else:
            failure({'key': key, 'reason': 'baseline failed; deeper checks deferred'})
    for key in ready:
        for depth in (1, 2, 3):
            launch(key, depth, 'mtpcheck')
        selection = RESULTS/f'mtp_best_{key}.json'
        select_code = ('import json,sys; from pathlib import Path; from sweep.mtp_check import best_all; '
                       'Path(sys.argv[3]).write_text(json.dumps(best_all(ckpts=[sys.argv[1]], '
                       'results_root=Path(sys.argv[2])),indent=2))')
        subprocess.run(['./ctr', 'python', '-c', select_code, key, str(RESULTS), str(selection)],
                       env=env, check=True)
        selected = json.loads(selection.read_text()).get(key, {})
        groups = {}
        for level in LEVELS.split(','):
            entry = selected.get(level, {})
            depth = entry.get('best_k')
            if depth in (1, 2, 3) and entry.get('depths', {}).get(str(depth), {}).get('eligible'):
                groups.setdefault(depth, []).append(level)
            elif depth is None:
                failure({'key': key, 'level': level, 'reason': 'no eligible greedy depth'})
        for depth, levels in groups.items():
            launch(key, depth, 'eval', ','.join(levels))
        save()
    state['status'] = 'complete_with_failures' if state['failures'] else 'complete'
    save()
    return int(bool(state['failures']))


if __name__ == '__main__':
    raise SystemExit(main())
