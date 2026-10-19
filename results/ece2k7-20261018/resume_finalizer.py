from pathlib import Path
import json, os, signal, subprocess, time
root=Path('/home/gopal21/AI_ECE_Tutor/Model_Benchmarks/results/ece2k7-20261018')
source=Path('/scratch/rowdy/gopal21/gb10_sweep/evals/ece2k7-20261018/source')
script=str(root/'finalize.py')
state=json.loads((root/'finalization.json').read_text())
pid=state['controller_pid']
proc=Path('/proc')/str(pid)
if proc.exists():
    command=(proc/'cmdline').read_bytes().split(b'\0')
    assert script.encode() in command, ('unexpected process',pid)
    assert proc.stat().st_uid == os.getuid(), 'unexpected process owner'
    os.kill(pid,signal.SIGTERM)
    for _ in range(20):
        if not proc.exists() or (proc/'stat').read_text().split()[2] == 'Z':
            break
        time.sleep(.1)
    else:
        raise RuntimeError('old finalizer did not stop; no replacement launched')
with (root/'finalizer.log').open('a') as log:
    child=subprocess.Popen(['python3',script,'--confirm-current'],cwd=source,
        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps({'old_pid':pid,'new_pid':child.pid,'preserved_jobs':[r.get('job_id') for r in state['confirmation_jobs']]}))
