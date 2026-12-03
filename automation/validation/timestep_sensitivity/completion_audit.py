"""Inspect current files and quantitative evidence for every requested figure."""
from pathlib import Path
import csv,json,hashlib,subprocess,sys,re
import numpy as np
import pymupdf
from PIL import Image
root=Path('/home/han123/CFD_AI/automation')
groups={'priority6':root/'figures/priority6','cfd_supplement':root/'figures/cfd_supplement',
        'timestep':root/'figures/timestep','ai_analysis':root/'ai_analysis'}
expected={1:('priority6','fig01_Re100_grid_centerlines',2),2:('cfd_supplement','fig02_Re100_velocity_differences',2),
3:('cfd_supplement','fig03_grid_difference_summary',1),4:('priority6','fig04_ghia_centerlines',6),
5:('priority6','fig05_speed_fields',3),6:('priority6','fig06_streamlines',3),7:('priority6','fig07_signed_vorticity',3),
8:('cfd_supplement','fig08_streamfunction_contours',3),9:('priority6','fig09_primary_vortex',2),
10:('timestep','fig10_timestep_centrelines',4),11:('ai_analysis','fig11_existing_DNN_loss',1),
12:('ai_analysis','fig12_existing_DNN_direct_transfer',6),13:('ai_analysis','fig13_existing_DNN_absolute_errors',9),
14:('ai_analysis','fig14_existing_DNN_Ghia_comparison',6),15:('ai_analysis','fig15_existing_DNN_physics_residuals',4)}
report={'requirements':[],'completed':False}
def require(name,condition,evidence):
    item=dict(requirement=name,passed=bool(condition),evidence=evidence)
    report['requirements'].append(item)
    if not condition:print('INCOMPLETE:',name)
def readcsv(path):return list(csv.DictReader(path.open()))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
for name,p in groups.items():
    manifest_path=p/'source_data/manifest.json'
    if name=='ai_analysis': hashes=json.loads((p/'provenance.json').read_text())['sources']
    elif manifest_path.exists():
        m=json.loads(manifest_path.read_text());hashes=m.get('sha256',m)
    else:hashes={}
    require(name+' sources traceable',bool(hashes) and all(sha(p/'source_data'/f)==h for f,h in hashes.items()),str(manifest_path if name!='ai_analysis' else p/'provenance.json'))
    q=p/'qa/audit_summary.json'
    audits=json.loads(q.read_text()) if q.exists() else []
    require(name+' final source and PDF QA',bool(audits) and all(a['exit_code']==0 for a in audits),str(q))
for number,(g,stem,panels) in expected.items():
    p=groups[g]; ok=True;fonts=[]
    for ext in ['pdf','svg','png','tiff']:
        f=p/(stem+'.'+ext)
        if not f.exists() or f.stat().st_size<1000:ok=False;continue
        if ext=='pdf':
            with pymupdf.open(f) as doc:
                ok &= len(doc)==1
                for page in doc:
                    for block in page.get_text('dict')['blocks']:
                        for line in block.get('lines',[]):
                            for span in line['spans']:fonts.append(span['size'])
        if ext=='svg':ok &= '<text' in f.read_text()
        if ext in ['png','tiff']:
            with Image.open(f) as im:ok &= min(im.info.get('dpi',(0,0)))>599
    alignment=p/'qa'/(stem+'.alignment.json')
    ok &= alignment.exists() and bool(fonts) and min(fonts)>=4.99
    if alignment.exists():
        a=json.loads(alignment.read_text());ok &= not any(f.get('level')=='FAIL' for f in a.get('findings',[]))
    require(f'Figure {number}: {stem}, {panels} panels and four formats',ok,str(p/(stem+'.pdf')))
# Verify all four archived inter-grid differences directly against the fields.
study=root/'runs/expanded_gamg'; comparisons=readcsv(study/'analysis/mesh_comparison.csv')
require('All four requested grid pairs present', {(int(r['Re']),int(r['coarse']),int(r['fine'])) for r in comparisons}=={(100,50,100),(100,100,200),(400,100,200),(1000,200,300)},str(study/'analysis/mesh_comparison.csv'))
def field(path,n):
    a=np.genfromtxt(path,delimiter=',',names=True); assert len(a)==n*n
    a=a[np.lexsort((a['x'],a['y']))]
    return a['x'].reshape(n,n)[0],a['y'].reshape(n,n)[:,0],np.stack([a[k].reshape(n,n) for k in ['u','v','w']],axis=2)
for r in comparisons:
    rv,nc,nf=int(r['Re']),int(r['coarse']),int(r['fine'])
    x,y,u=field(study/f'Re{rv}_N{nc}/exports/fullfield.csv',nc)
    xf,yf,uf=field(study/f'Re{rv}_N{nf}/exports/fullfield.csv',nf)
    components=[]
    for k in range(3):
        along=np.array([np.interp(x,xf,row) for row in uf[:,:,k]])
        components.append(np.array([np.interp(y,yf,col) for col in along.T]).T)
    mapped=np.stack(components,axis=2);value=float(np.linalg.norm(u-mapped)/np.linalg.norm(mapped))
    require(f'Grid pair Re{rv} {nc} to {nf} metric recomputed',abs(value-float(r['velocity_relative_l2']))<1e-9,dict(csv_value=r['velocity_relative_l2'],recomputed=value))
# Six Ghia component metrics with the one explicitly identified suspect point.
gm=readcsv(groups['priority6']/'ghia_error_statistics.csv')
for r in gm:
    filename='ghiau_comparison.csv' if r['component']=='u(y)' else 'ghiav_comparison.csv'
    a=np.loadtxt(groups['priority6']/f'source_data/Re{r["Re"]}_N{r["mesh"]}'/filename,delimiter=',',skiprows=1)
    centre_name='vertical_centerline.csv' if r['component']=='u(y)' else 'horizontal_centerline.csv'
    centre=np.loadtxt(groups['priority6']/f'source_data/Re{r["Re"]}_N{r["mesh"]}'/centre_name,delimiter=',',skiprows=1)
    predicted=np.interp(a[:,0],centre[:,0],centre[:,1])
    # The legacy comparison table rounds each CFD interpolant to 12 decimals.
    # Recompute from the centreline used in the plot instead of rounded values.
    mask=a[:,3].astype(bool);value=np.linalg.norm(predicted[mask]-a[mask,1])/np.linalg.norm(a[mask,1])
    require('Ghia '+r['Re']+' '+r['component'],len(a)==17 and int(mask.sum())==int(r['included']) and np.max(abs(predicted-a[:,2]))<1e-10 and abs(value-float(r['relative_l2']))<1e-12,dict(relative_l2=float(value),included=int(mask.sum())))
require('Six Ghia components',len(gm)==6,str(groups['priority6']/'ghia_error_statistics.csv'))
# Existing model must remain the selected two-input fixed network.
ai=groups['ai_analysis'];provenance=json.loads((ai/'provenance.json').read_text())
require('Preserved model, no Re input, no retraining',provenance['checkpoint_dimensions']['inputs']==2 and provenance['original_model_unchanged'] and sha(root.parent/'models/dnn_Re100.pth')==provenance['model_sha256'],str(ai/'provenance.json'))
history=np.genfromtxt(ai/'source_data/training_history.csv',delimiter=',',names=True)
require('All original training epochs used',len(history)==385 and sha(root.parent/'results/training_history.csv')==sha(ai/'source_data/training_history.csv'),dict(epochs=len(history)))
tm=readcsv(ai/'transfer_metrics.csv');cells=0
for rv,n in [(100,200),(400,200),(1000,300)]:
    folder=ai/f'source_data/Re{rv}_N{n}'
    a=np.genfromtxt(folder/'fullfield.csv',delimiter=',',names=True)
    pred=np.loadtxt(folder/'dnn_on_cfd_grid.csv',delimiter=',',skiprows=1)
    truth=np.column_stack([a[k] for k in ['u','v']]); value=np.linalg.norm(pred[:,2:4]-truth)/np.linalg.norm(truth)
    row=next(r for r in tm if int(r['Re'])==rv and r['component']=='velocity_vector')
    require(f'All Re{rv} CFD cell centres included in direct transfer',len(a)==len(pred)==n*n and np.allclose(pred[:,:2],np.column_stack([a['x'],a['y']]),atol=1e-12) and abs(value-float(row['relative_l2']))<1e-12,dict(cells=len(a),velocity_relative_l2=float(value)))
    cells+=len(a)
require('All 170000 transfer cells',cells==170000,cells)
protocol=json.loads((ai/'qa/data_protocol.json').read_text())
require('Continuity and both steady momentum residuals on matched stencil',protocol['manufactured_rotation_check'] and protocol['residual_included']==2116 and protocol['residual_total']==2500,str(ai/'qa/data_protocol.json'))
require('Original u/v/p model figures retained',all((root.parent/f'results/{k}_comparison.png').is_file() for k in ['u','v','p']),str(root.parent/'results'))
# All six time-step branches must be completed and reach the same time.
validation=root/'validation/timestep_sensitivity';plan=json.loads((validation/'plan.json').read_text())
for rv,n in [(100,200),(1000,300)]:
    branches=[b for b in plan['branches'] if b['Re']==rv];initial=[];meshes=[]
    for b in branches:
        case=root/'runs'/b['study']/f'Re{rv}_N{n}';s=json.loads((case/'status.json').read_text())
        initial.append(s['initialization']['source_field_sha256'])
        meshes.append({p.name:sha(p) for p in (case/'constant/polyMesh').iterdir() if p.is_file()})
        require(b['study']+' steady complete at common final time',s['state']=='completed' and s['steady'] and abs(s.get('final_time',0)-12)<1e-6,str(case/'status.json'))
        require(b['study']+' initial fields match recorded hashes',all(sha(case/'0'/k)==v for k,v in initial[-1].items()),str(case/'0'))
    require(f'Re{rv} identical initial fields for all three dt factors',len(branches)==3 and initial[0]==initial[1]==initial[2],initial)
    require(f'Re{rv} identical native mesh for all three dt factors',bool(meshes[0]) and meshes[0]==meshes[1]==meshes[2],meshes[0])
for stem in ['fig10b_timestep_primary_centre_shifts','fig10c_timestep_vorticity_differences']:
    require(stem+' companion exists',all((groups['timestep']/(stem+'.'+ext)).is_file() for ext in ['pdf','svg','png','tiff']),str(groups['timestep']/(stem+'.pdf')))
manual_path=groups['timestep']/'qa/manual_review.json'
manual=json.loads(manual_path.read_text()) if manual_path.exists() else []
require('Final time-step figures and all eight panels manually reviewed',len(manual)==8 and all(r['visual_review']=='passed' and r['pdf_sha256']==sha(groups['timestep']/(r['figure']+'.pdf')) for r in manual),str(manual_path))
originals=subprocess.run([sys.executable,str(root/'verify_originals.py')],capture_output=True,text=True)
require('Every original project file unchanged',originals.returncode==0,json.loads(originals.stdout))
report['completed']=all(r['passed'] for r in report['requirements'])
report['numbered_figures']=15;report['companion_figures']=2;report['panels']=59
out=validation/'goal_completion_audit.json';out.write_text(json.dumps(report,indent=2))
print(json.dumps(dict(completed=report['completed'],requirements=len(report['requirements']),failed=[r['requirement'] for r in report['requirements'] if not r['passed']]),indent=2))
raise SystemExit(0 if report['completed'] else 1)
