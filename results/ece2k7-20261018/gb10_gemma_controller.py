#!/usr/bin/env python3
"""Preview or run the seven existing Gemma eval profiles sequentially on Rowdy."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import time


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--results-root', type=Path, required=True)
    ap.add_argument('--profiles', type=Path)
    ap.add_argument('--execute', action='store_true')
    args = ap.parse_args()
    args.source = args.source.resolve()
    args.results_root = args.results_root.resolve()
    profile_path = args.profiles or args.source/'sweep/gemma_ece2k7.json'
    data = json.loads(profile_path.read_text())
    profiles = {p['key']: p for p in data['profiles']}
    order = ['gemma4-e2b-bf16-base', 'gemma4-e2b-bf16-lora', 'gemma4-26b-a4b-bf16-base',
             'gemma4-31b-bf16-base', 'gemma4-31b-w4a16-base',
             'gemma4-31b-bf16-lora', 'gemma4-31b-w4a16-lora']
    manifest = []
    for key in order:
        p = profiles[key]
        assert re.fullmatch(r'[a-z0-9-]+', key)
        env = {'SWEEP_ROOT': str(args.source), 'RESULTS_ROOT': str(args.results_root),
               'EVAL_FILE': str(args.source/'evals/ece2k7.jsonl'), 'CONC': '8',
               'SWEEP_JOB_PREFIX': 'ev-gemma-', 'ADAPTER_PATH': p.get('adapter', ''),
               'EXTRA_SERVE_ARGS': shlex.join(p['extra_serve_args']),
               'REQUEST_EXTRAS': json.dumps(data['request_extras'], separators=(',', ':'))}
        command = ['bash', str(args.source/'sweep/submit.sh'), '--parsable', '--wait',
                   '-J', 'ev-gemma-'+key, '-t', '01:00:00', '-o',
                   str(args.results_root/'logs/%x-%j.out'),
                   str(args.source/'sweep/reference.sbatch'), p['model'], key,
                   p['model_label'], p['fmt'], p['parser'], str(int(p['moe']))]
        manifest.append({'profile': p, 'environment': env, 'command': command, 'status': 'planned'})
    status = {'started_utc': stamp(), 'controller_pid': os.getpid(), 'state': 'preview',
              'source': str(args.source), 'results_root': str(args.results_root), 'jobs': manifest,
              'additional_artifacts': data.get('additional_artifacts', [])}
    if not args.execute:
        print(json.dumps(status, indent=2))
        return
    for required in ('sweep/reference_eval.py', 'sweep/reference.sbatch', 'sweep/submit.sh',
                     'evals/ece2k7.jsonl', 'ctr'):
        if not (args.source/required).is_file():
            raise SystemExit('missing isolated source prerequisite: '+required)
    for entry in manifest:
        p = entry['profile']
        for path in (p['model'], p.get('adapter')):
            if path and not Path(path).is_dir():
                raise SystemExit('missing model/adapter directory: '+path)
    args.results_root.mkdir(parents=True, exist_ok=True)
    (args.results_root/'logs').mkdir(exist_ok=True)
    status_path = args.results_root/'gemma_controller.json'
    # Never accidentally overwrite an existing controller's submission history.
    if status_path.exists():
        raise SystemExit('controller status already exists: '+str(status_path))

    def save():
        status['updated_utc'] = stamp()
        temporary = status_path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(status, indent=2)+'\n')
        temporary.replace(status_path)

    status['state'] = 'running'
    save()
    for entry in manifest:
        entry['status'] = 'waiting_for_queue'
        save()
        while True:
            result = subprocess.run(['squeue', '-u', os.environ['USER'], '-h', '-o', '%j'],
                                    text=True, capture_output=True)
            if result.returncode == 0:
                names = [line.strip() for line in result.stdout.splitlines() if line.strip()]
                if len(names) < 4 and not any(n.startswith('ev-gemma-') for n in names):
                    break
                entry['queue_note'] = f'{len(names)} queued jobs; waiting for total<4 and no ev-gemma job'
            else:
                entry['queue_note'] = 'squeue failed; no submission attempted'
            save()
            time.sleep(30)
        key = entry['profile']['key']
        entry.update(status='submitting', submitted_utc=stamp())
        save()
        with (args.results_root/'logs'/f'{key}.submit.log').open('w') as log:
            process = subprocess.Popen(entry['command'], cwd=args.source,
                                       env={**os.environ, **entry['environment']},
                                       stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                       stderr=log, text=True, bufsize=1)
            for line in process.stdout:
                log.write(line)
                log.flush()
                match = re.fullmatch(r'(\d+)(?:;[^\s]+)?', line.strip())
                if match:
                    entry.update(job_id=match.group(1), status='submitted')
                    save()
            rc = process.wait()
        entry.update(status='completed' if rc == 0 else 'failed',
                     returncode=rc, finished_utc=stamp())
        save()
    status['state'] = 'finished'
    status['finished_utc'] = stamp()
    save()


if __name__ == '__main__':
    main()
