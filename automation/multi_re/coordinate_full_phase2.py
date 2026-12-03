"""Full study coordinator, invoked only after the pilot passes manual review."""
from pathlib import Path
import os,json,time,subprocess,sys,signal
root=Path('/home/han123/CFD_AI');stage=root/'automation/multi_re';logs=root/'results/multi_re/stage2_20261121/logs';work=Path(__file__).parent
torchpy=root.parent/'OpenFOAM/.venv/bin/python';plotpy=root/'automation/.venv/bin/python'
assert json.loads((root/'results/multi_re/stage2_20261121/figures/pilot/qa/manual_review.json').read_text())['passed']
assert json.loads((root/'results/multi_re/stage2_20261121/comparison/pilot_verification.json').read_text())['passed']
state=dict(state='starting',started_at=time.time());children=[];handles=[]
def save():
    p=stage/'full_pipeline.tmp';p.write_text(json.dumps(state,indent=2));p.replace(stage/'full_pipeline.json')
def spawn(label,args):
    handle=(logs/(label+'.log')).open('a');handles.append(handle)
    proc=subprocess.Popen(args,cwd=root,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True);children.append(proc)
    state[label+'_pid']=proc.pid;save();return proc
def poll_cfd():
    code=cfd.poll()
    if code is not None and code!=0:raise RuntimeError('Full CFD stopped with exit '+str(code))
def run(label,args):
    state['state']=label;save();proc=spawn(label,args)
    while proc.poll() is None:poll_cfd();time.sleep(2)
    if proc.returncode:raise RuntimeError(label+' exited '+str(proc.returncode))
def wait_cases(values):
    state['state']='waiting_for_'+str(values);save()
    while True:
        ready=True
        for rv in values:
            p=root/f'automation/runs/multi_re_extended_v1/Re{rv}_N300/status.json'
            s=json.loads(p.read_text()) if p.exists() else {}
            ready &= s.get('state')=='completed' and bool(s.get('steady'))
        if ready:return
        poll_cfd()
        if cfd.poll() is not None:raise RuntimeError('CFD ended without required cases '+str(values))
        time.sleep(5)
try:
    save()
    cfg=root/'automation/config/multi_re_20261121/extended_cfd.yaml'
    cfd=spawn('full_CFD',['bash','-lc',f'source /usr/lib/openfoam/openfoam2606/etc/bashrc; {plotpy} {root}/automation/run_study.py --config {cfg} --resume'])
    run('training_two',[str(torchpy),'scripts/train_multi_re.py','--phase','full','--experiment','two','--resume'])
    wait_cases([800])
    run('training_four',[str(torchpy),'scripts/train_multi_re.py','--phase','full','--experiment','four','--resume'])
    wait_cases([600,800])
    run('training_six',[str(torchpy),'scripts/train_multi_re.py','--phase','full','--experiment','six','--resume'])
    run('full_scalers',[str(torchpy),str(work/'verify_model_scalers.py'),'--phase','full'])
    wait_cases([700,1200])
    while cfd.poll() is None:time.sleep(2)
    assert cfd.returncode==0
    run('full_CFD_report',[str(plotpy),str(work/'correct_phase2_cfd_report.py'),'multi_re_extended_v1'])
    run('full_benchmark',[str(torchpy),'scripts/benchmark_multi_re.py','--phase','full'])
    run('full_evaluation_audit',[str(plotpy),'scripts/evaluate_multi_re.py','--phase','full'])
    run('full_plot',[str(plotpy),'scripts/plot_multi_re.py','--phase','full'])
    run('full_figure_QA',[str(plotpy),str(work/'audit_multi_re.py'),'--phase','full'])
    state.update(state='ready_for_manual_review',finished_at=time.time());save();print(json.dumps(state),flush=True)
except BaseException as exc:
    state.update(state='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=str(exc));save();raise
finally:
    for child in reversed(children):
        if child.poll() is None:
            os.killpg(child.pid,signal.SIGINT)
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGTERM);child.wait()
    for h in handles:h.close()
