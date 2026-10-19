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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lane', required=True)
    parser.add_argument('--ckpt', action='append', required=True)
    parser.add_argument('--existing-zero', action='append', default=[], help='KEY=JOB already launched')
    args = parser.parse_args()
    os.chdir(SOURCE)
    env = {**os.environ, 'SWEEP_ROOT': str(SOURCE), 'SWEEP_CKPT_ROOT': str(CHECKPOINTS),
           'RESULTS_ROOT': str(RESULTS), 'BUDGETS': str(RESULTS/'budgets.json'),
           'SWEEP_JOB_PREFIX': f'ev-{args.lane}-', 'CONC': '8', 'STRESS': '1',
           'QUESTIONS_PER_STUDENT': '2', 'LATENCY_TARGET': '30', 'PYTHONUNBUFFERED': '1'}
    existing = dict(value.split('=', 1) for value in args.existing_zero)
    state = {'lane': args.lane, 'keys': args.ckpt, 'status': 'running', 'jobs': [], 'failures': []}
    status_file = RESULTS/f'core_{args.lane}.json'

    def save():
        state['updated_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        temp = status_file.with_suffix('.tmp')
        temp.write_text(json.dumps(state, indent=2)+'\n')
        temp.replace(status_file)

    def output(command):
        return subprocess.check_output(command, text=True, env=env).strip()

    def wait(job):
        while output(['squeue', '-h', '-j', str(job), '-o', '%i']):
            time.sleep(20)
        for _ in range(6):
            rows = output(['sacct', '-n', '-X', '-j', str(job), '--format=State,ExitCode', '-P']).splitlines()
            if rows and rows[0].split('|')[0] not in ('RUNNING', 'PENDING', 'COMPLETING'):
                return rows[0]
            time.sleep(5)
        return 'ACCOUNTING_UNAVAILABLE|unknown'

    def launch(key, k, kind, levels=LEVELS, limit=None):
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
            state['failures'].append({'key': key, 'k': k, 'kind': kind, 'submission_error': run.stderr[-2000:]})
            save()
            return False
        job = run.stdout.strip().split(';')[0]
        row = {'key': key, 'k': k, 'kind': kind, 'levels': levels, 'job_id': job, 'state': 'submitted'}
        state['jobs'].append(row)
        save()
        print(json.dumps(row), flush=True)
        row['state'] = wait(job)
        save()
        if not row['state'].startswith('COMPLETED|0:0'):
            state['failures'].append(dict(row))
            save()
            return False
        return True

    save()
    ready = []
    # Finish baselines for the lane before spending time on extra draft depths.
    for key in args.ckpt:
        if key in existing:
            job = existing[key]
            row = {'key': key, 'k': 0, 'kind': 'pilot,mtpcheck,eval', 'job_id': job, 'state': 'existing'}
            state['jobs'].append(row)
            save()
            row['state'] = wait(job)
            ok = row['state'].startswith('COMPLETED|0:0')
            save()
            if ok:
                # Existing initial allocation omitted ramps; a tiny smoke pass keeps evals intact.
                launch(key, 0, 'smoke', limit=1)
        else:
            kind = 'pilot,mtpcheck,eval' if key == 'q36a3b-nvfp4-base' else 'mtpcheck,eval'
            ok = launch(key, 0, kind)
        if ok:
            ready.append(key)
        else:
            state['failures'].append({'key': key, 'reason': 'baseline failed; deeper checks deferred'})
            save()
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
                state['failures'].append({'key': key, 'level': level, 'reason': 'no eligible greedy depth'})
        for depth, levels in groups.items():
            launch(key, depth, 'eval', ','.join(levels))
        save()
    state['status'] = 'complete_with_failures' if state['failures'] else 'complete'
    save()
    return int(bool(state['failures']))


if __name__ == '__main__':
    raise SystemExit(main())
