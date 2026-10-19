"""Run the real finalizer entrypoint and audit CLI with isolated scheduler fixtures."""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[3]
FINALIZER = ROOT/'results/ece2k7-20261018/finalize.py'
KEYS = ('ornith9b-bf16-base','ornith9b-nvfp4-base','swift27b-bf16-base',
        'swift27b-nvfp4-base-ukisai','q36a3b-nvfp4-base')


@pytest.fixture
def experiment(tmp_path):
    spec=importlib.util.spec_from_file_location('audit_fixture',ROOT/'sweep/tests/test_audit_mtp_grid.py')
    fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
    seed=tmp_path/'seed';seed.mkdir()
    seed_root,dataset=fixture.grid.__wrapped__(seed)
    results=tmp_path/'results';results.mkdir()
    source=tmp_path/'source';(source/'evals').mkdir(parents=True)
    shutil.copyfile(dataset,source/'evals/ece2k7.jsonl')
    for key in KEYS:
        for kind in ('runs','stress'):
            for entry in (seed_root/kind).iterdir():
                target=results/kind/entry.name.replace(fixture.KEY,key)
                shutil.copytree(entry,target)
                for data in target.rglob('*.json'):
                    data.write_text(data.read_text().replace(fixture.KEY,key))
        saved=seed_root/f'mtp_best_{fixture.KEY}.json'
        (results/f'mtp_best_{key}.json').write_text(saved.read_text().replace(fixture.KEY,key))
    for lane,keys in [('core',list(KEYS[:2])),('swift',list(KEYS[2:4])),('q36',[KEYS[4]])]:
        (results/f'core_{lane}.json').write_text(json.dumps({'status':'complete','keys':keys,'failures':[]}))
    (results/'qref_status.json').write_text(json.dumps({'status':'finished'}))
    (results/'gemma_controller.json').write_text(json.dumps({'state':'finished'}))
    (results/'confirmation_analysis_ready.json').write_text('{}')
    shutil.copyfile(ROOT/'results/ece2k7-20261018/run_core.py',results/'run_core.py')
    binary=tmp_path/'bin';binary.mkdir()
    (binary/'squeue').write_text('#!/bin/sh\nexit 0\n');(binary/'squeue').chmod(0o755)
    ctr=source/'ctr'
    ctr.write_text('''#!/usr/bin/env python3
import json,os,pathlib,subprocess,sys
args=sys.argv[1:]
with pathlib.Path(os.environ['HARNESS_RESULTS'],'commands.jsonl').open('a') as f:f.write(json.dumps(args)+'\\n')
if args[:3]==['python','-m','sweep.audit_mtp_grid']:
 raise SystemExit(subprocess.run([os.environ['HARNESS_PYTHON'],*args[1:]]).returncode)
if args[:4]==['python','-m','sweep.pipeline','confirm']: print(json.dumps({'launches':[]}))
elif args[0]=='python' and (args[1] in ['-m'] or pathlib.Path(args[1]).name in ['report_results.py','regrade_runs.py','verify_completion.py']): pass
else: raise SystemExit('unexpected boundary command: '+repr(args))
''')
    ctr.chmod(0o755)
    # Execute the actual production __main__ block after replacing only fixed deployment paths.
    wrapper=tmp_path/'entrypoint.py'
    wrapper.write_text('''import ast,importlib.util,pathlib,sys
path=pathlib.Path(sys.argv[1]);root=pathlib.Path(sys.argv[2]);source=pathlib.Path(sys.argv[3])
s=importlib.util.spec_from_file_location('real_finalizer',path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
m.ROOT=root;m.SOURCE=source;m.CHECKPOINTS=root/'checkpoints';m.__dict__['__name__']='__main__'
sys.argv=[str(path)]
tree=ast.parse(path.read_text());block=tree.body[-1]
exec(compile(ast.Module(body=[block],type_ignores=[]),str(path),'exec'),m.__dict__)
''')
    import os
    env={**os.environ,'PATH':str(binary)+':'+os.environ['PATH'],'PYTHONPATH':str(ROOT),
         'HARNESS_RESULTS':str(results),'HARNESS_PYTHON':sys.executable,'PYTHONDONTWRITEBYTECODE':'1'}
    command=[sys.executable,str(wrapper),str(FINALIZER),str(results),str(source)]
    return results,command,env


def execute(experiment):
    results,command,env=experiment
    process=subprocess.run(command,env=env,text=True,capture_output=True,timeout=30)
    return process,json.loads((results/'finalization.json').read_text())


def test_failed_last_job_cannot_complete_using_only_baseline_coverage(experiment):
    # Removing the grid gate would falsely finish after baseline/card validation succeeds.
    results,_,_=experiment
    key='swift27b-nvfp4-base-ukisai'
    for level in ('off','low','medium','high'):
        shutil.rmtree(results/'runs'/f'{key}.{level}.mtp3')
        shutil.rmtree(results/'stress'/f'{key}.{level}.mtp3')
    (results/'core_swift.json').write_text(json.dumps({'status':'complete_with_failures',
        'keys':list(KEYS[2:4]),'failures':[{'job_id':'913','state':'TIMEOUT|0:0'}]}))
    process,state=execute(experiment)
    assert process.returncode!=0,(process.stdout,process.stderr)
    assert state['status']=='needs_review'
    audit=json.loads((results/'mtp_grid_validation.json').read_text())
    assert audit['status']=='incomplete'
    assert audit['agreement_complete']==audit['capacity_complete']==76
    assert len(audit['missing_configurations'])==4
    commands=[json.loads(x) for x in (results/'commands.jsonl').read_text().splitlines()]
    assert not any(Path(x[1]).name=='verify_completion.py' for x in commands if len(x)>1)


def test_all_eighty_valid_cells_allow_terminal_completion(experiment):
    # Rejecting disagreement itself, or omitting the grid audit, must fail this.
    results,_,_=experiment
    process,state=execute(experiment)
    assert process.returncode==0,(process.stdout,process.stderr)
    assert state['status']=='complete'
    audit=json.loads((results/'mtp_grid_validation.json').read_text())
    assert audit['status']=='complete'
    assert audit['agreement_complete']==audit['capacity_complete']==80
    assert all(x['saved_selection_valid'] and not x['provisional'] for x in audit['selections'])


def test_invalid_saved_depth_blocks_completion_even_when_eighty_runs_exist(experiment):
    # A count-only gate would accept a wrongly qualified faster draft depth.
    results,_,_=experiment
    path=results/f'mtp_best_{KEYS[0]}.json'
    data=json.loads(path.read_text());data[KEYS[0]]['off']['best_k']=1
    path.write_text(json.dumps(data))
    process,state=execute(experiment)
    assert process.returncode!=0,(process.stdout,process.stderr)
    assert state['status']=='needs_review'
    audit=json.loads((results/'mtp_grid_validation.json').read_text())
    assert audit['agreement_complete']==audit['capacity_complete']==80
    assert audit['status']=='integrity_failures'
    assert any('best_k' in error for error in audit['integrity_errors'])
