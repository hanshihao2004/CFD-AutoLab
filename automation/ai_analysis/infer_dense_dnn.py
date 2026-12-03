from pathlib import Path
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
import json,hashlib,shutil
import numpy as np
import torch
from torch import nn
torch.set_num_threads(1);torch.set_num_interop_threads(1)
cpus=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{cpus[min(1,len(cpus)-1)]});os.nice(10)
project=Path('/home/han123/CFD_AI');root=project/'automation/ai_analysis';data=root/'source_data'
info=json.loads((root/'provenance.json').read_text());model_file=project/'models/dnn_Re100.pth'
assert hashlib.sha256(model_file.read_bytes()).hexdigest()==info['model_sha256']
ckpt=torch.load(model_file,map_location='cpu',weights_only=True)
model=nn.Sequential(nn.Linear(2,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,3))
model.load_state_dict({k.removeprefix('network.'):v for k,v in ckpt['model_state_dict'].items()});model.eval()
def predict(points):
    out=[]
    with torch.no_grad():
        for part in np.array_split(points,max(1,int(np.ceil(len(points)/4096)))):
            t=torch.as_tensor(part,dtype=torch.float32)
            out.append((model((t-ckpt['x_mean'])/ckpt['x_std'])*ckpt['y_std']+ckpt['y_mean']).numpy())
    return np.concatenate(out)
for re_value,n in [(100,200),(400,200),(1000,300)]:
    case=data/f'Re{re_value}_N{n}'
    target=case/'dnn_on_cfd_grid.csv';assert not target.exists()
    a=np.genfromtxt(case/'fullfield.csv',delimiter=',',names=True);points=np.column_stack([a['x'],a['y']])
    prediction=predict(points)
    assert np.isfinite(prediction).all() and prediction.shape==(n*n,3)
    np.savetxt(target,np.column_stack([points,prediction]),delimiter=',',header='x_over_L,y_over_L,u_over_U,v_over_U,p_over_U2',comments='')
    info['sources'][str(target.relative_to(data))]=hashlib.sha256(target.read_bytes()).hexdigest()
assert hashlib.sha256(model_file.read_bytes()).hexdigest()==info['model_sha256']
(root/'provenance.json').write_text(json.dumps(info,indent=2))
shutil.copyfile(Path(__file__),root/'infer_dense_dnn.py')
print('Predicted every cell centre on all three finest CFD grids; original network unchanged.')
