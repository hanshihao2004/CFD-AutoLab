from pathlib import Path
import json,csv,re,hashlib,shutil
import numpy as np
root=Path('/home/han123/CFD_AI/automation');validation=root/'validation/timestep_sensitivity'
plan=json.loads((validation/'plan.json').read_text())
dest=root/'figures/timestep';dest.mkdir(exist_ok=True);data=dest/'source_data';data.mkdir(exist_ok=True)
rows=[];complete=[];pending=[]
for re_value,n in [(100,200),(1000,300)]:
    branches=sorted([b for b in plan['branches'] if b['Re']==re_value],key=lambda b:b['timestep_factor'])
    available=[]
    for b in branches:
        case=root/'runs'/b['study']/f'Re{re_value}_N{n}'
        state=json.loads((case/'status.json').read_text())
        if state['state']!='completed' or not state['steady']:pending.append(dict(study=b['study'],state=state['state']));continue
        available.append((b,case,state))
    if len(available)!=3:continue
    assert len({json.dumps(s['initialization']['source_field_sha256'],sort_keys=True) for b,c,s in available})==1
    assert all(abs(s['final_time']-12)<1e-6 for b,c,s in available)
    records=[]
    for b,case,state in available:
        a=np.genfromtxt(case/'exports/fullfield.csv',delimiter=',',names=True)
        assert len(a)==n*n and all(np.isfinite(a[k]).all() for k in a.dtype.names)
        a=a[np.lexsort((a['x'],a['y']))]
        target=data/b['study'];target.mkdir(exist_ok=True)
        for name in ['fullfield.csv','vertical_centerline.csv','horizontal_centerline.csv','vortices.json','metrics.json','convergence.csv']:
            source=case/'exports'/name;path=target/name
            if path.exists():assert path.read_bytes()==source.read_bytes()
            else:shutil.copyfile(source,path)
        for name,source in [('status.json',case/'status.json'),('controlDict',case/'system/controlDict'),('config.yaml',root/b['config'])]:
            path=target/name
            if path.exists():assert path.read_bytes()==source.read_bytes()
            else:shutil.copyfile(source,path)
        dt=float(re.search(r'\bdeltaT\s+([\deE.+-]+);',(case/'system/controlDict').read_text())[1])
        assert abs(dt-b['nominal_dt'])<1e-10
        centre=json.loads((case/'exports/vortices.json').read_text())['primary']
        records.append((b,case,state,a,dt,centre))
    _,base,_,a0,dt0,c0=records[0]
    velocity0=np.column_stack([a0[k] for k in ['u','v','w']]);omega0=a0['omega_z']
    for b,case,state,a,dt,centre in records:
        np.testing.assert_array_equal(a['x'],a0['x']);np.testing.assert_array_equal(a['y'],a0['y'])
        velocity=np.column_stack([a[k] for k in ['u','v','w']])
        def rel(value,ref):return float(np.linalg.norm(value-ref)/max(np.linalg.norm(ref),1e-30))
        row=dict(Re=re_value,mesh=n,factor=b['timestep_factor'],actual_delta_t=dt,nominal_delta_t=b['nominal_dt'],
            final_relaxation_time=state['final_time'],max_courant=state['max_courant'],velocity_relative_l2=rel(velocity,velocity0),
            vorticity_relative_l2=rel(a['omega_z'],omega0),vorticity_rms=float(np.sqrt(np.mean(a['omega_z']**2))),
            primary_x=centre['x'],primary_y=centre['y'],primary_dx=centre['x']-c0['x'],primary_dy=centre['y']-c0['y'],
            primary_displacement=float(np.hypot(centre['x']-c0['x'],centre['y']-c0['y'])))
        for name in ['vertical','horizontal']:
            q=np.loadtxt(case/'exports'/f'{name}_centerline.csv',delimiter=',',skiprows=1)
            q0=np.loadtxt(base/'exports'/f'{name}_centerline.csv',delimiter=',',skiprows=1)
            np.testing.assert_array_equal(q[:,0],q0[:,0]);row[name+'_relative_l2']=rel(q[:,1],q0[:,1])
        rows.append(row)
    table=dest/f'vorticity_difference_Re{re_value}_quarter_minus_base.csv'
    delta=records[2][3]['omega_z']-omega0
    np.savetxt(table,np.column_stack([a0['x'],a0['y'],delta]),delimiter=',',header='x_over_L,y_over_L,delta_omega_z_L_over_U',comments='')
    complete.append(re_value)
with (dest/'timestep_statistics.csv').open('w',newline='') as f:
    if rows:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
(dest/'analysis_state.json').write_text(json.dumps(dict(complete_Re=complete,pending=pending,
    complete=(len(complete)==2),method=plan['method'],limitation=plan['limitation']),indent=2))
shutil.copyfile(validation/'plan.json',data/'plan.json')
(data/'manifest.json').write_text(json.dumps({str(p.relative_to(data)):hashlib.sha256(p.read_bytes()).hexdigest()
    for p in data.rglob('*') if p.is_file() and p.name!='manifest.json'},indent=2))
print(json.dumps(dict(complete_Re=complete,pending=pending,rows=rows),indent=2))
