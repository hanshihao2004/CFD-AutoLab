"""Create isolated same-state, same-mesh steady-restart timestep comparisons."""
from pathlib import Path
import hashlib,json,re,shutil,sys
import yaml
root=Path('/home/han123/CFD_AI/automation');sys.path.insert(0,str(root))
from core.foam import generate
from run_study import times,field
config_dir=root/'config/timestep_validation';config_dir.mkdir(exist_ok=True)
base=json.loads((root/'runs/expanded_gamg/config.json').read_text())
plan=[]
for re_value,n in [(100,200),(1000,300)]:
    source=root/f'runs/expanded_gamg/Re{re_value}_N{n}'
    record=json.loads((source/'status.json').read_text());assert record['state']=='completed' and record['steady']
    source_time,folder=times(source)[-1]
    dt=float(re.search(r'\bdeltaT\s+([\deE.+-]+);',(source/'system/controlDict').read_text())[1])
    steps_per_unit=round(1/dt)
    assert abs(1/steps_per_unit-dt)<1e-10
    for factor in (1,2,4):
        cfg=json.loads(json.dumps(base));name=f'timestep_Re{re_value}_N{n}_d{factor}'
        cfg['study']=name;cfg['experiments']=[dict(Re=re_value,meshes=[n])]
        cfg['initialization']='rest'
        cfg['solver']['max_time']=12
        cfg['solver']['delta_t_max']=1/(steps_per_unit*factor)*(1+1e-10)
        cfg['solver']['target_co']=.31
        cfg['resources']['wall_seconds']=14400
        path=config_dir/(name+'.yaml')
        if path.exists():raise FileExistsError(path)
        path.write_text(yaml.safe_dump(cfg,sort_keys=False))
        study=root/'runs'/name;case=study/f'Re{re_value}_N{n}'
        if case.exists():raise FileExistsError(case)
        shutil.copytree(root/'templates/cavity',case)
        generate(case,cfg,re_value,n)
        shutil.copytree(source/'constant/polyMesh',case/'constant/polyMesh')
        snapshots={}
        for name_field in ('U','p','phi'):
            shutil.copyfile(folder/name_field,case/'0'/name_field)
            snapshots[name_field]=hashlib.sha256((folder/name_field).read_bytes()).hexdigest()
        state=dict(state='created',Re=re_value,mesh=n,
            config_sha256=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest(),
            nu=cfg['fluid']['U']*cfg['fluid']['L']/re_value,steady=False,consecutive=0,
            history=[],max_courant=0,elapsed_seconds=0,
            initialization=dict(method='identical-mesh steady restart',source=str(source.relative_to(root)),
                source_time=source_time,source_field_sha256=snapshots,
                caution='Steady-restart sensitivity, not transient-startup time-accuracy verification.'))
        (case/'status.json').write_text(json.dumps(state,indent=2))
        field(case/'0/U',n*n,3)
        plan.append(dict(study=cfg['study'],config=str(path.relative_to(root)),Re=re_value,mesh=n,
            timestep_factor=factor,nominal_dt=1/(steps_per_unit*factor),source_time=source_time,
            relaxation_duration=12,initial_field_sha256=snapshots))
validation=root/'validation/timestep_sensitivity';validation.mkdir(exist_ok=True)
(validation/'plan.json').write_text(json.dumps(dict(method='Common steady initial state per Re, fixed same-grid U/p/phi, 12 convective times per branch, original steady gate retained.',
    limitation='This tests sensitivity of the steady solution and relaxation over the stated interval; it does not establish transient time accuracy.',branches=plan),indent=2))
print(json.dumps(plan,indent=2))
