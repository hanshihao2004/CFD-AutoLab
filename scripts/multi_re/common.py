"""Stage-two shared data/model contracts. Never infer split from directory contents."""
from pathlib import Path
import os,json,hashlib,time,re
for _thread_key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[_thread_key]='2'
import numpy as np
ROOT=Path(os.environ.get('CFD_AI_ROOT','/home/han123/CFD_AI')).resolve()
PHASE=ROOT/'automation/multi_re';PROTOCOL=Path(os.environ.get('CFD_MULTI_RE_PROTOCOL',str(PHASE/'protocol.json'))).resolve()
RUN_ID=os.environ.get('CFD_MULTI_RE_RUN_ID','stage2_20261121')
if not re.fullmatch(r'[A-Za-z0-9_-]+',RUN_ID):raise ValueError('Run ID must be a simple directory name')
DATA=ROOT/'data/multi_re'/RUN_ID
MODELS=ROOT/'models/multi_re'/RUN_ID
RESULTS=ROOT/'results/multi_re'/RUN_ID
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def protocol():
    c=json.loads(PROTOCOL.read_text());sets=[set(c['split'][k]) for k in ['train','validation','interpolation','extrapolation']]
    assert all(not (a&b) for i,a in enumerate(sets) for b in sets[i+1:]),'Overlapping Reynolds splits forbidden'
    assert all(r>0 and str(r) in c['source_cases'] for s in sets for r in s)
    return c
def writejson(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False));tmp.replace(path)
def gpu_environment():
    # Process-local ROCDXG settings, set BEFORE importing torch.
    os.environ.setdefault('HSA_ENABLE_DXG_DETECTION','1')
    paths=['/opt/rocm/lib','/usr/lib/wsl/lib']
    current=os.environ.get('LD_LIBRARY_PATH','')
    os.environ['LD_LIBRARY_PATH']=':'.join(paths+([current] if current else []))
    for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ.setdefault(k,'2')
def sample_grid(n):
    v=(np.arange(n)+.5)/n;X,Y=np.meshgrid(v,v)
    return np.column_stack([X.ravel(),Y.ravel()])
def interpolate(x,y,field,points):
    if not (np.all(np.diff(x)>0) and np.all(np.diff(y)>0)):raise ValueError('CFD interpolation requires strictly increasing coordinates')
    unique_x=np.unique(points[:,0]);unique_y=np.unique(points[:,1])
    if unique_x.min()<x.min() or unique_x.max()>x.max() or unique_y.min()<y.min() or unique_y.max()>y.max():raise ValueError('Extrapolation outside CFD cell centres forbidden')
    along=np.array([np.interp(unique_x,x,row) for row in field])
    out=np.array([np.interp(unique_y,y,col) for col in along.T]).T
    expected=np.column_stack([np.tile(unique_x,len(unique_y)),np.repeat(unique_y,len(unique_x))])
    np.testing.assert_allclose(points,expected,atol=1e-12)
    return out.ravel()
def load_native(re_value):
    cfg=protocol();case=ROOT/cfg['source_cases'][str(re_value)]
    status=json.loads((case/'status.json').read_text())
    if status['state']!='completed' or not status['steady']:raise RuntimeError(f'CFD not ready: {case}')
    path=case/'exports/fullfield.csv';a=np.genfromtxt(path,delimiter=',',names=True)
    n=status['mesh'];assert len(a)==n*n
    a=a[np.lexsort((a['x'],a['y']))]
    assert all(np.isfinite(a[k]).all() for k in a.dtype.names)
    assert np.all(a['Re']==re_value) and np.allclose(a['nu'],cfg['U']*cfg['L']/re_value,rtol=1e-10)
    x=a['x'].reshape(n,n)[0]/cfg['L'];y=a['y'].reshape(n,n)[:,0]/cfg['L']
    if not (np.all(np.diff(x)>0) and np.all(np.diff(y)>0)):raise ValueError('Duplicated or unordered CFD coordinates')
    expected=(np.arange(n)+.5)/n
    np.testing.assert_allclose(x,expected,rtol=0,atol=1e-10,err_msg='Source geometry does not match configured L')
    np.testing.assert_allclose(y,expected,rtol=0,atol=1e-10,err_msg='Source geometry does not match configured L')
    np.testing.assert_allclose(a['x'].reshape(n,n)/cfg['L'],np.broadcast_to(x,(n,n)),atol=1e-12)
    np.testing.assert_allclose(a['y'].reshape(n,n)/cfg['L'],np.broadcast_to(y[:,None],(n,n)),atol=1e-12)
    return a,x,y,n,path
def prepare_one(re_value,allow_benchmark=False):
    cfg=protocol();split=cfg['split'];role=next(k for k,v in split.items() if re_value in v)
    if role in ['interpolation','extrapolation'] and not allow_benchmark:raise ValueError('Benchmark preparation requires explicit evaluation permission')
    DATA.mkdir(parents=True,exist_ok=True)
    a,x,y,n,path=load_native(re_value);key=DATA/f'Re{re_value}.npz';metadata=DATA/f'Re{re_value}.json'
    if key.exists():
        m=json.loads(metadata.read_text());assert m['source_sha256']==sha(path) and m['npz_sha256']==sha(key)
        assert m['csv_sha256']==sha(DATA/f'Re{re_value}.csv')
        assert m['protocol_sha256']==sha(PROTOCOL)
        return m
    points=sample_grid(cfg['sampling']['grid']);U=cfg['U'];pressure=a['p_kinematic']/U**2
    native_mean=float(pressure.mean());raw=np.stack([a['u']/U,a['v']/U,pressure-native_mean],axis=1).reshape(n,n,3)
    values=np.column_stack([interpolate(x,y,raw[:,:,k],points) for k in range(3)])
    sample_offset=float(values[:,2].mean());values[:,2]-=sample_offset
    features=np.column_stack([points,np.full(len(points),np.log10(re_value))])
    with key.open('xb') as f:np.savez_compressed(f,X=features,Y=values,Re=np.array(re_value),nu=np.array(U*cfg['L']/re_value))
    csv_path=DATA/f'Re{re_value}.csv'
    with csv_path.open('x') as f:np.savetxt(f,np.column_stack([points,np.full(len(points),re_value),np.full(len(points),U*cfg['L']/re_value),values]),delimiter=',',header='x_over_L,y_over_L,Re,nu,u_over_U,v_over_U,p_zero_mean_over_U2',comments='')
    m=dict(Re=re_value,role=role,samples=len(points),native_mesh=n,native_samples=len(a),source=str(path.relative_to(ROOT)),source_sha256=sha(path),
        pressure_native_mean_over_U2=native_mean,pressure_interpolated_mean_removed=sample_offset,protocol_sha256=sha(PROTOCOL),npz_sha256=sha(key),csv_sha256=sha(csv_path),
        sampling='All 100x100 common cell centres, bilinear interpolation without extrapolation',created_at=time.time())
    writejson(metadata,m);return m
def load_dataset(re_values,purpose='train'):
    cfg=protocol();allowed=set(cfg['split']['train']) if purpose=='train' else set(cfg['split']['validation']) if purpose=='validation' else set(cfg['split']['interpolation']+cfg['split']['extrapolation']+cfg['split']['train'])
    if not set(re_values)<=allowed:raise ValueError(f'Reynolds leakage guard: {purpose} forbids {re_values}')
    X=[];Y=[];records=[]
    for re_value in re_values:
        prepare_one(re_value,allow_benchmark=(purpose=='evaluate'))
        with np.load(DATA/f'Re{re_value}.npz',allow_pickle=False) as a:X.append(a['X']);Y.append(a['Y'])
        records.append(json.loads((DATA/f'Re{re_value}.json').read_text()))
    assert len({len(a) for a in X})==1,'Equal samples per condition required'
    return np.concatenate(X),np.concatenate(Y),records
def model_class():
    import torch
    class DNN(torch.nn.Module):
        def __init__(self,inputs=3):
            super().__init__();layers=[];width=inputs
            for hidden in protocol()['model']['hidden']:layers.extend([torch.nn.Linear(width,hidden),torch.nn.ReLU()]);width=hidden
            layers.append(torch.nn.Linear(width,3));self.network=torch.nn.Sequential(*layers)
        def forward(self,x):return self.network(x)
    return DNN
def metrics(pred,true):
    d=pred-true;sse=float(np.sum(d*d));sst=float(np.sum((true-np.mean(true))**2))
    return dict(mae=float(np.mean(abs(d))),rmse=float(np.sqrt(np.mean(d*d))),relative_l2=float(np.sqrt(sse)/max(float(np.linalg.norm(true)),1e-30)),r2=1-sse/max(sst,1e-30))
def finite_derivatives(values,n):
    a=values.reshape(n,n,3);h=1/n
    ux=np.gradient(a[:,:,0],h,axis=1,edge_order=2);uy=np.gradient(a[:,:,0],h,axis=0,edge_order=2)
    vx=np.gradient(a[:,:,1],h,axis=1,edge_order=2);vy=np.gradient(a[:,:,1],h,axis=0,edge_order=2)
    return ux+vy,vx-uy
