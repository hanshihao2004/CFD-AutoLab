"""Advance the pilot when its real CFD producers finish; never restart a solver."""
from pathlib import Path
import os,json,time,subprocess,sys,signal
root=Path('/home/han123/CFD_AI');stage=root/'automation/multi_re';logs=root/'results/multi_re/stage2_20261121/logs'
torchpy=root.parent/'OpenFOAM/.venv/bin/python';plotpy=root/'automation/.venv/bin/python';work=Path(__file__).parent
state={'state':'waiting_for_development_CFD','started_at':time.time()}
def save():
    temp=stage/'pilot_pipeline.tmp';temp.write_text(json.dumps(state,indent=2));temp.replace(stage/'pilot_pipeline.json')
def cfd_live():
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():continue
        try:
            args=(entry/'cmdline').read_bytes().split(b'\0')
            if any(a.endswith(b'/run_study.py') for a in args) and any(a.endswith(b'/pilot_cfd.yaml') for a in args):return True
        except OSError:pass
    return False
def ready(values):
    for rv in values:
        p=root/f'automation/runs/multi_re_pilot_v1/Re{rv}_N200/status.json'
        if not p.exists():return False
        s=json.loads(p.read_text())
        if s['state']!='completed' or not s['steady']:return False
    return True
def wait_cfd(values):
    while not ready(values):
        if not cfd_live():raise RuntimeError(f'Pilot CFD producer stopped before {values} completed; inspect solver logs')
        time.sleep(5)
def run(label,args):
    state['state']=label;save()
    with (logs/(label+'.log')).open('a') as log:
        result=subprocess.run(args,cwd=root,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError(f'{label} exited {result.returncode}; inspect {logs/(label+".log")}')
try:
    save();wait_cfd([200,300])
    run('pilot_prepare',[str(plotpy),'scripts/prepare_multi_re.py','--phase','pilot'])
    run('pilot_training',[str(torchpy),'scripts/train_multi_re.py','--phase','pilot','--resume'])
    state['state']='waiting_for_benchmark_CFD';save();wait_cfd([500])
    # Wait for producer's final summary/result, not just its final field export.
    while cfd_live():time.sleep(2)
    result=json.loads((root/'automation/runs/multi_re_pilot_v1/result.json').read_text());assert result['exit_code']==0
    run('pilot_benchmark',[str(torchpy),'scripts/benchmark_multi_re.py','--phase','pilot'])
    run('pilot_evaluation_audit',[str(plotpy),'scripts/evaluate_multi_re.py','--phase','pilot'])
    run('pilot_plot',[str(plotpy),'scripts/plot_multi_re.py','--phase','pilot'])
    run('pilot_figure_QA',[str(plotpy),str(work/'audit_multi_re.py'),'--phase','pilot'])
    state.update(state='ready_for_manual_review',finished_at=time.time());save();print(json.dumps(state),flush=True)
except BaseException as exc:
    state.update(state='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=str(exc));save();raise
