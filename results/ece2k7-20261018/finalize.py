"""Wait for the durable lanes, export core frontiers, and confirm their picks once."""
from datetime import datetime, timezone
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

ROOT = Path('/home/gopal21/AI_ECE_Tutor/Model_Benchmarks/results/ece2k7-20261018')
SOURCE = Path('/scratch/rowdy/gopal21/gb10_sweep/evals/ece2k7-20261018/source')
CHECKPOINTS = Path('/scratch/rowdy/gopal21/gb10_sweep/evals/ece2k7-20261018/checkpoints')
KEYS = ['ornith9b-bf16-base','ornith9b-nvfp4-base','swift27b-bf16-base',
        'swift27b-nvfp4-base-ukisai','q36a3b-nvfp4-base']


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def recover_submission(row, env):
    """Recover an acknowledged Slurm submission; never blindly repeat an ambiguous one."""
    name = row['job_name']
    commands = [
        ['squeue', '-u', 'gopal21', '-h', '-o', '%i|%j'],
        ['sacct', '-u', 'gopal21', '-n', '-X', '-S', row['intent_utc'],
         '--format=JobIDRaw,JobName%128', '-P'],
    ]
    for command in commands:
        result = subprocess.run(command, env={**env, 'TZ':'UTC'}, text=True, capture_output=True)
        if result.returncode:
            raise RuntimeError('cannot resolve submission: '+result.stderr[-1000:])
        matches = set()
        for line in result.stdout.splitlines():
            fields = line.split('|')
            if len(fields) >= 2 and fields[0].isdigit() and fields[1] == name:
                matches.add(fields[0])
        if len(matches) == 1:
            return matches.pop()
        if len(matches) > 1:
            raise RuntimeError('ambiguous submission for '+name)
    raise RuntimeError('unacknowledged submission for '+name+'; inspect Slurm before retrying')


def main(confirm_current=False):
    os.chdir(SOURCE)
    env = {**os.environ,'SWEEP_ROOT':str(SOURCE),'SWEEP_CKPT_ROOT':str(CHECKPOINTS),
           'RESULTS_ROOT':str(ROOT/'core'),'BUDGETS':str(ROOT/'budgets.json'),
           'SWEEP_JOB_PREFIX':'ev-final-','MPLCONFIGDIR':'/tmp/gb10-ece2k7-mpl','PYTHONUNBUFFERED':'1'}
    path = ROOT/'finalization.json'
    state = read(path) or {'status':'waiting_for_lanes','confirmation_jobs':[],'failures':[],'recoveries':[]}
    if state.get('status') in ('complete','complete_with_failures'):
        return
    state['controller_pid'] = os.getpid()

    def save(status=None):
        if status:
            state['status'] = status
        state['updated_utc'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(state,indent=2)+'\n')
        temp.replace(path)

    def run(command, *, capture=False):
        result = subprocess.run(command,env=env,text=True,capture_output=capture)
        if result.returncode:
            raise RuntimeError('command failed: '+repr(command)+'\n'+((result.stderr or '')[-2000:]))
        return result.stdout if capture else None

    def report():
        run(['./ctr','python',str(ROOT/'regrade_runs.py'),'--results',str(ROOT),
             '--eval-file','evals/ece2k7.jsonl','--json',str(ROOT/'grading_upgrade.json')])
        run(['./ctr','python',str(ROOT/'report_results.py'),'--eval-file','evals/ece2k7.jsonl'])

    spec = importlib.util.spec_from_file_location('core_controller',ROOT/'run_core.py')
    controller = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(controller)

    def confirmation_manifest():
        preview = ['./ctr','python','-m','sweep.pipeline','confirm','--eval-file','evals/ece2k7.jsonl',
                   '--results-root',str(ROOT/'core'),'--budgets',str(ROOT/'budgets.json'),'--job-time','03:00:00']
        for key in KEYS:
            preview += ['--ckpt',key]
        return json.loads(run(preview,capture=True))

    def confirm(manifest):
        save('confirming_model_card_sampling')
        for index,item in enumerate(manifest['launches']):
            if item['blocked']:
                state['failures'].append({'confirmation':item['key'],'blocked':item['blocked']})
                continue
            identity = (item['key'],item['k'],tuple(item['levels']))
            prior = next((row for row in state['confirmation_jobs']
                          if (row['key'],row['k'],tuple(row['levels'])) == identity),None)
            if prior is None:
                while True:
                    queue = run(['squeue','-u','gopal21','-h','-o','%j'],capture=True).splitlines()
                    if len(queue) < 4 and not any(name.startswith('ev-final-') for name in queue):
                        break
                    time.sleep(30)
                command = [part for part in item['command'] if part != '--wait']
                job_name = f'ev-final-{index}-{item["key"]}-k{item["k"]}-{uuid.uuid4().hex[:8]}'
                command[command.index('-J')+1] = job_name
                prior = {'key':item['key'],'k':item['k'],'levels':item['levels'],
                         'job_name':job_name,'intent_utc':datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S'),
                         'state':'submission_intent','manifest':item}
                state['confirmation_jobs'].append(prior)
                save()  # Persist identity before sbatch so a lost acknowledgement cannot duplicate work.
                launch_env = {**env,**item['env'],'SWEEP_ROOT':str(SOURCE),'SWEEP_CKPT_ROOT':str(CHECKPOINTS),
                              'SWEEP_JOB_PREFIX':'ev-final-'}
                result = subprocess.run(command,env=launch_env,text=True,capture_output=True)
                if result.returncode:
                    prior.update(state='submission_failed',submission_error=result.stderr)
                    state['failures'].append({'confirmation':dict(prior)})
                    save()
                    continue
                job = result.stdout.strip().split(';')[0]
                if not job.isdigit():
                    raise RuntimeError('unexpected confirmation job id '+repr(job))
                prior.update(job_id=job,state='submitted')
                save()
            elif prior.get('state') == 'submission_failed':
                continue
            elif not prior.get('job_id'):
                prior['job_id'] = recover_submission(prior,env)
                save()
            prior['state'] = controller.wait_for_job(prior['job_id'],env=env)
            if not prior['state'].startswith('COMPLETED|0:0'):
                failure = {'confirmation':dict(prior)}
                if failure not in state['failures']:
                    state['failures'].append(failure)
            save()
            report()

    if confirm_current:
        if not (ROOT/'confirmation_analysis_ready.json').is_file():
            raise RuntimeError('confirmation analysis fix has not been reviewed and enabled')
        report()
        run(['./ctr','python','-m','sweep.frontier','--results',str(ROOT/'core'),'--latency-target','30'])
        early = confirmation_manifest()
        (ROOT/'early_confirmation_manifest.json').write_text(json.dumps(early,indent=2)+'\n')
        confirm(early)

    while True:
        pending = []
        for lane in ('core','swift','q36'):
            journal = read(ROOT/f'core_{lane}.json')
            if journal.get('status') not in ('complete','complete_with_failures'):
                pending.append(lane)
                pid = journal.get('controller_pid')
                alive = True
                if pid:
                    try:
                        os.kill(pid,0)
                    except ProcessLookupError:
                        alive = False
                attempts = sum(item['lane'] == lane for item in state['recoveries'])
                if journal and not alive and attempts < 3:
                    command = [sys.executable,str(ROOT/'run_core.py'),'--lane',lane,'--resume']
                    for key in journal['keys']:
                        command += ['--ckpt',key]
                    with (ROOT/f'core_{lane}_auto_resume.log').open('a') as output:
                        child = subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=output,
                                                 stderr=subprocess.STDOUT,start_new_session=True,env=env)
                    state['recoveries'].append({'lane':lane,'pid':child.pid,'previous_pid':pid})
                elif journal and not alive and attempts >= 3:
                    raise RuntimeError(f'{lane} controller repeatedly exited; preserved journal needs review')
        for filename,key in [('qref_status.json','status'),('gemma_controller.json','state')]:
            if read(ROOT/filename).get(key) != 'finished':
                pending.append(filename)
        gemma = subprocess.run(['squeue','-u','gopal21','-h','-o','%j'],text=True,capture_output=True)
        if gemma.returncode or any(name.startswith('ev-gemma-') for name in gemma.stdout.splitlines()):
            pending.append('Gemma/GGUF allocation')
        state['pending'] = pending
        save('waiting_for_lanes')
        report()
        if not pending:
            break
        time.sleep(60)
    # A reviewed qualification fix must be installed before stochastic MTP analysis.
    if not (ROOT/'confirmation_analysis_ready.json').is_file():
        raise RuntimeError('confirmation analysis fix has not been reviewed and enabled')
    for lane in ('core','swift','q36'):
        for failure in read(ROOT/f'core_{lane}.json').get('failures',[]):
            state['failures'].append({'lane':lane,'detail':failure})
    save('validating_mtp_grid')
    grid_path = ROOT/'mtp_grid_validation.json'
    run(['./ctr','python','-m','sweep.audit_mtp_grid','--results',str(ROOT),
         '--eval-file','evals/ece2k7.jsonl','--output',str(grid_path)],capture=True)
    grid = read(grid_path)
    selections = grid.get('selections', [])
    expected = {(key,level) for key in KEYS for level in ('off','low','medium','high')}
    if (grid.get('status') != 'complete' or grid.get('expected_configurations') != 80
            or grid.get('agreement_complete') != 80 or grid.get('capacity_complete') != 80
            or grid.get('missing_configurations') or grid.get('integrity_errors')
            or len(selections) != 20
            or {(row.get('ckpt_key'),row.get('level')) for row in selections} != expected
            or any(row.get('saved_selection_valid') is not True or row.get('provisional')
                   for row in selections)):
        raise RuntimeError('MTP grid validation did not establish 80 complete checks/ramps and 20 valid selections; see '+str(grid_path))
    state['mtp_grid_validation'] = {'path':str(grid_path),'agreement_complete':80,
                                   'capacity_complete':80,'selection_groups_verified':20}
    save('building_greedy_frontiers')
    report()
    for command in (
        ['./ctr','python','-m','sweep.mtp_check','--all','--results-root',str(ROOT/'core')],
        ['./ctr','python','-m','sweep.frontier','--results',str(ROOT/'core'),'--latency-target','30'],
        ['./ctr','python','-m','sweep.charts','--results',str(ROOT/'core'),'--out',str(ROOT/'core/charts'),'--top-k','15','--latency-target','30']):
        run(command)
    manifest = confirmation_manifest()
    (ROOT/'confirmation_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    confirm(manifest)
    save('building_final_reports')
    report()
    run(['./ctr','python','-m','sweep.frontier','--results',str(ROOT/'core'),'--sampling','card',
         '--latency-target','30','--out',str(ROOT/'core/confirmation_frontier.csv')])
    run(['./ctr','python','-m','sweep.charts','--results',str(ROOT/'core'),'--sampling','card',
         '--out',str(ROOT/'core/confirmation_charts'),'--top-k','15','--latency-target','30'])
    run(['./ctr','python',str(ROOT/'verify_completion.py'),'--results',str(ROOT),'--eval-file','evals/ece2k7.jsonl',
         '--confirmed-picks',str(ROOT/'confirmation_manifest.json'),'--json',str(ROOT/'completion_validation.json')])
    save('complete_with_failures' if state['failures'] else 'complete')
    report()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--confirm-current',action='store_true',help='confirm current qualified picks while remaining lanes finish')
    args = parser.parse_args()
    lock = (ROOT/'finalization.lock').open('w')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('another finalizer is already active')
    try:
        main(args.confirm_current)
    except Exception as error:
        path = ROOT/'finalization.json'
        state = read(path)
        state.update(status='needs_review',error=f'{type(error).__name__}: {error}',
                     updated_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'))
        path.write_text(json.dumps(state,indent=2)+'\n')
        raise
