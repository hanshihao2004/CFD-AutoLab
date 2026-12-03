from pathlib import Path
import sys,json,subprocess,time
root=Path('/home/han123/CFD_AI/automation')
validation=root/'validation/timestep_sensitivity'
plan=json.loads((validation/'plan.json').read_text())
state=dict(state='running',started_at=time.time(),completed=[])
def save():
    p=validation/'batch_status.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2));tmp.replace(p)
save()
try:
    for branch in plan['branches']:
        state['active_study']=branch['study'];save()
        log=validation/(branch['study']+'.scheduler.log')
        with log.open('a') as f:
            result=subprocess.run([str(root/'.venv/bin/python'),str(root/'run_study.py'),'--config',str(root/branch['config']),'--resume'],cwd=root,stdout=f,stderr=subprocess.STDOUT)
        if result.returncode:
            state.update(state='stopped',exit_code=result.returncode);save();raise SystemExit(result.returncode)
        state['completed'].append(branch['study']);save()
    state.update(state='completed',finished_at=time.time());state.pop('active_study',None);save()
except KeyboardInterrupt:
    state['state']='interrupted';save();raise
