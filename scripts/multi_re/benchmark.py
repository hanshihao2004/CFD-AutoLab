"""Benchmark is unlocked only after validation-selected models are frozen."""
import argparse,csv,sys,json,time,fcntl,shutil
from common import *
gpu_environment()
import torch
def predict(checkpoint,features,legacy=False):
    model=model_class()(inputs=2 if legacy else 3)
    model.load_state_dict(checkpoint['model_state_dict']);model.to('cuda').eval()
    stats={k:torch.as_tensor(checkpoint[k],dtype=torch.float32,device='cuda') for k in ['x_mean','x_std','y_mean','y_std']}
    outputs=[]
    with torch.no_grad():
        for a in np.array_split(features,max(1,int(np.ceil(len(features)/4096)))):
            x=torch.as_tensor(a[:,:2] if legacy else a,dtype=torch.float32,device='cuda')
            outputs.append((model((x-stats['x_mean'])/stats['x_std'])*stats['y_std']+stats['y_mean']).cpu().numpy())
    return np.concatenate(outputs).astype(np.float64)
def checkpoint_for(run):
    if run=='legacy_Re100':
        path=ROOT/'models/dnn_Re100.pth';return torch.load(path,map_location='cpu',weights_only=True),dict(model_sha256=sha(path),train_Re=[100],source=str(path.relative_to(ROOT)))
    path=MODELS/run/'best.pth';record=json.loads((MODELS/run/'selection.json').read_text());assert sha(path)==record['model_sha256']
    return torch.load(path,map_location='cpu',weights_only=True),record
def evaluate(phase='pilot'):
    cfg=protocol();torch.set_num_threads(2);torch.set_num_interop_threads(1)
    if not torch.cuda.is_available():raise RuntimeError('ROCm unavailable')
    runs=['pilot_three','legacy_Re100'] if phase=='pilot' else ['full_two','full_four','full_six','legacy_Re100']
    # Validate all selections before opening ANY benchmark source field.
    snapshots={run:checkpoint_for(run) for run in runs}
    lock=RESULTS/'comparison'/(phase+'_model_seal.json')
    sealed={run:r['model_sha256'] for run,(c,r) in snapshots.items()}
    finished=RESULTS/'comparison'/(phase+'_evaluation_status.json')
    if finished.exists():
        old=json.loads(finished.read_text());assert old['model_seal']==sealed
        assert all(sha(RESULTS/k)==h for k,h in old['tables_sha256'].items())
        print('Already completed and verified',phase,flush=True);return
    lock.parent.mkdir(parents=True,exist_ok=True)
    if lock.exists():assert json.loads(lock.read_text())['models']==sealed,'Model changed after benchmark was opened'
    else:writejson(lock,dict(models=sealed,sealed_at=time.time(),protocol_sha256=sha(PROTOCOL),selection='Re300 validation only; no benchmark-derived tuning'))
    re_values=[100]+(cfg['pilot']['benchmark'] if phase=='pilot' else cfg['split']['interpolation']+cfg['split']['extrapolation'])
    rows=[];continuity=[];n=cfg['sampling']['grid'];mask=np.zeros((n,n),bool);mask[2:-2,2:-2]=True
    for re_value in re_values:
        _,truth,_=load_dataset([re_value],'evaluate');features=sample_grid(n);X=np.column_stack([features,np.full(len(features),np.log10(re_value))])
        # CFD truth is used only below for comparison; not passed to inference.
        truth_div,truth_omega=finite_derivatives(truth,n)
        kind='in_distribution' if re_value==100 else 'extrapolation' if phase=='pilot' or re_value==1200 else 'interpolation'
        for run,(checkpoint,record) in snapshots.items():
            out=RESULTS/('comparison' if kind=='in_distribution' else kind)/phase/run/f'Re{re_value}'
            if out.exists() and not (out/'evaluation.json').exists():
                # Preserve an interrupted evaluation attempt instead of overwriting it.
                archived=out.with_name(out.name+'_partial_'+str(time.time_ns()));shutil.move(str(out),str(archived))
            if out.exists():
                saved=json.loads((out/'evaluation.json').read_text());assert saved['model_sha256']==record['model_sha256'] and saved['protocol_sha256']==sha(PROTOCOL)
                rows.extend(saved['metrics']);continuity.append(saved['continuity']);continue
            out.mkdir(parents=True)
            raw=predict(checkpoint,X,legacy=(run=='legacy_Re100'));raw_bias=float(raw[:,2].mean());pred=raw.copy();pred[:,2]-=raw_bias
            div,omega=finite_derivatives(pred,n)
            source_metadata=json.loads((DATA/f'Re{re_value}.json').read_text())
            case_rows=[]
            for k,component in enumerate(['u','v','p']):
                row=dict(phase=phase,model=run,kind=kind,Re=re_value,nu=cfg['U']*cfg['L']/re_value,training_conditions=len(record['train_Re']),component=component,samples=len(truth),**metrics(pred[:,k],truth[:,k]))
                rows.append(row);case_rows.append(row)
            row=dict(phase=phase,model=run,kind=kind,Re=re_value,nu=cfg['U']*cfg['L']/re_value,training_conditions=len(record['train_Re']),component='velocity_vector',samples=len(truth),**metrics(pred[:,:2],truth[:,:2]))
            rows.append(row);case_rows.append(row)
            rc=dict(phase=phase,model=run,kind=kind,Re=re_value,nu=cfg['U']*cfg['L']/re_value,
                points_total=n*n,points_included=int(mask.sum()),grid=n,CFD_continuity_rms=float(np.sqrt(np.mean(truth_div[mask]**2))),
                DNN_continuity_rms=float(np.sqrt(np.mean(div[mask]**2))),DNN_continuity_mae=float(np.mean(abs(div[mask]))),
                vorticity_relative_l2=float(np.linalg.norm((omega-truth_omega)[mask])/np.linalg.norm(truth_omega[mask])),
                prediction_pressure_mean_removed=raw_bias,diagnostic='Matched central finite differences; two-cell halo excluded; interpolation/truncation error remain.')
            continuity.append(rc)
            values=np.column_stack([features,truth,pred,abs(pred-truth),truth_div.ravel(),div.ravel(),truth_omega.ravel(),omega.ravel(),mask.ravel().astype(int)])
            np.savetxt(out/'comparison.csv',values,delimiter=',',header='x,y,u_cfd,v_cfd,p_cfd,u_dnn,v_dnn,p_dnn,abs_u,abs_v,abs_p,continuity_cfd,continuity_dnn,omega_cfd,omega_dnn,included_derivative',comments='')
            # Keep raw network wall predictions for profile comparison.
            coordinate=np.linspace(0,1,201)
            for name,pts,k in [('vertical',np.column_stack([np.full(201,.5),coordinate]),0),('horizontal',np.column_stack([coordinate,np.full(201,.5)]),1)]:
                outputs=predict(checkpoint,np.column_stack([pts,np.full(201,np.log10(re_value))]),legacy=(run=='legacy_Re100'))
                native=ROOT/cfg['source_cases'][str(re_value)]/'exports'/f'{name}_centerline.csv'
                c=np.loadtxt(native,delimiter=',',skiprows=1);ref=np.interp(coordinate,c[:,0],c[:,1])
                np.savetxt(out/(name+'_centerline.csv'),np.column_stack([coordinate,ref,outputs[:,k]]),delimiter=',',header='coordinate,cfd,dnn',comments='')
            # Additional whole-native-grid metrics avoid judging only the coarser diagnostic grid.
            a,xx,yy,nn,src=load_native(re_value);nativeX=np.column_stack([a['x']/cfg['L'],a['y']/cfg['L'],np.full(len(a),np.log10(re_value))])
            nativePred=predict(checkpoint,nativeX,legacy=(run=='legacy_Re100'));nativePred[:,2]-=nativePred[:,2].mean()
            nativeTruth=np.column_stack([a['u']/cfg['U'],a['v']/cfg['U'],a['p_kinematic']/cfg['U']**2]);nativeTruth[:,2]-=nativeTruth[:,2].mean()
            native_metrics={k:metrics(nativePred[:,i],nativeTruth[:,i]) for i,k in enumerate(['u','v','p'])}
            writejson(out/'native_grid_metrics.json',dict(mesh=nn,samples=len(a),metrics=native_metrics,source_sha256=sha(src),model_sha256=record['model_sha256']))
            writejson(out/'evaluation.json',dict(model_sha256=record['model_sha256'],protocol_sha256=sha(PROTOCOL),source=source_metadata,
                metrics=case_rows,continuity=rc,normalization='Stored training-only checkpoint scaler; no evaluation fitting',native_metric_file='native_grid_metrics.json'))
            print(f'{phase} {run} Re={re_value}: velocity L2={row["relative_l2"]:.4g}',flush=True)
    summary=[]
    for run in runs:
        for kind in ['interpolation','extrapolation']:
            for component in ['u','v','p','velocity_vector']:
                selected=[r for r in rows if r['model']==run and r['kind']==kind and r['component']==component]
                if not selected:continue
                summary.append(dict(phase=phase,model=run,kind=kind,component=component,condition_count=len(selected),
                    **{'mean_'+key:float(np.mean([r[key] for r in selected])) for key in ['mae','rmse','relative_l2','r2']}))
    tables=[(RESULTS/'comparison'/f'{phase}_metrics.csv',rows),(RESULTS/'comparison'/f'{phase}_continuity.csv',continuity),
        (RESULTS/'comparison'/f'{phase}_group_summary.csv',summary)]
    for kind in ['interpolation','extrapolation']:
        selected=[r for r in rows if r['kind']==kind]
        if selected:tables.append((RESULTS/kind/f'{phase}_metrics.csv',selected))
    table_hashes={}
    for path,table in tables:
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            with path.open(newline='') as f:old=list(csv.DictReader(f))
            assert old==[{k:str(v) for k,v in r.items()} for r in table],'Existing table differs; refusing overwrite'
        else:
            with path.open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
        table_hashes[str(path.relative_to(RESULTS))]=sha(path)
    writejson(finished,dict(state='completed',models=runs,Re=re_values,rows=len(rows),model_seal=sealed,tables_sha256=table_hashes))
def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['pilot','full'],default='pilot');a=p.parse_args()
    with (PHASE/'.gpu.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another multi-Re GPU job is running')
        evaluate(a.phase)
if __name__=='__main__':main()
