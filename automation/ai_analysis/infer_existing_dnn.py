"""Read-only inference of the preserved two-input Re100 network, on a common grid."""
from pathlib import Path
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
import sys,json,hashlib,shutil
import numpy as np
import torch
from torch import nn
torch.set_num_threads(1);torch.set_num_interop_threads(1)
try:
    cpus=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,{cpus[min(1,len(cpus)-1)]});os.nice(10)
except AttributeError:pass
root=Path('/home/han123/CFD_AI');dest=root/'automation/ai_analysis'
dest.mkdir(exist_ok=False);data=dest/'source_data';data.mkdir()
model_file=root/'models/dnn_Re100.pth'
before=hashlib.sha256(model_file.read_bytes()).hexdigest()
checkpoint=torch.load(model_file,map_location='cpu',weights_only=True)
class DNN(nn.Module):
    def __init__(self):
        super().__init__();self.network=nn.Sequential(nn.Linear(2,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,3))
    def forward(self,x):return self.network(x)
model=DNN();model.load_state_dict(checkpoint['model_state_dict']);model.eval()
stats={k:torch.as_tensor(checkpoint[k],dtype=torch.float32).detach().cpu() for k in ['x_mean','x_std','y_mean','y_std']}
assert stats['x_mean'].numel()==2 and stats['y_mean'].numel()==3
def predict(points):
    results=[]
    with torch.no_grad():
        for batch in np.array_split(points,max(1,int(np.ceil(len(points)/4096)))):
            x=torch.as_tensor(batch,dtype=torch.float32)
            results.append((model((x-stats['x_mean'])/stats['x_std'])*stats['y_std']+stats['y_mean']).numpy())
    return np.concatenate(results)
saved=np.genfromtxt(root/'results/fullfield_predictions_Re100.csv',delimiter=',',names=True)
actual=predict(np.column_stack([saved['x'],saved['y']]))
stored=np.column_stack([saved[k] for k in ['u_pred','v_pred','p_pred']])
maximum=float(np.max(abs(actual-stored)))
assert maximum<1e-5,maximum
n=50;x=(np.arange(n)+.5)/n;X,Y=np.meshgrid(x,x);points=np.column_stack([X.ravel(),Y.ravel()]);predicted=predict(points)
np.savetxt(data/'existing_dnn_common_grid.csv',np.column_stack([points,predicted]),delimiter=',',
    header='x_over_L,y_over_L,u_over_U,v_over_U,p_over_U2',comments='')
coordinate=np.linspace(0,1,201)
for name,points in [('vertical',np.column_stack([np.full(201,.5),coordinate])),('horizontal',np.column_stack([coordinate,np.full(201,.5)]))]:
    predictions=predict(points)
    np.savetxt(data/f'existing_dnn_{name}_centreline.csv',np.column_stack([coordinate,predictions]),delimiter=',',header='coordinate,u_over_U,v_over_U,p_over_U2',comments='')
for name in ['training_history.csv','fullfield_predictions_Re100.csv']:
    shutil.copyfile(root/'results'/name,data/name)
study=root/'automation/runs/expanded_gamg'
for re_value,mesh in [(100,200),(400,200),(1000,300)]:
    case=study/f'Re{re_value}_N{mesh}'
    assert json.loads((case/'status.json').read_text())['state']=='completed'
    target=data/case.name;target.mkdir()
    for name in ['fullfield.csv','vertical_centerline.csv','horizontal_centerline.csv','ghiau_comparison.csv','ghiav_comparison.csv']:
        shutil.copyfile(case/'exports'/name,target/name)
assert hashlib.sha256(model_file.read_bytes()).hexdigest()==before
provenance=dict(model_kind='Existing Re100-only DNN, two inputs x,y; no Re input; no retraining',
    protocol='Identical predicted field and centreline at every comparison Re, because this preserved model has no conditional Re input. Cross-Re plots measure direct transfer failure/success, not a trained multi-Re surrogate.',
    model_sha256=before,training_history_sha256=hashlib.sha256((data/'training_history.csv').read_bytes()).hexdigest(),
    saved_prediction_max_absolute_difference=maximum,torch_version=torch.__version__,device='cpu',
    grid=n,centreline_points=201,boundary_values='Raw network outputs at walls, not replaced with exact CFD values.',
    original_model_unchanged=True,checkpoint_dimensions=dict(inputs=2,outputs=3,hidden_layers=4,hidden_width=128),
    sources={str(p.relative_to(data)):hashlib.sha256(p.read_bytes()).hexdigest() for p in data.rglob('*') if p.is_file()})
(dest/'provenance.json').write_text(json.dumps(provenance,indent=2))
shutil.copyfile(Path(__file__),dest/'infer_existing_dnn.py')
print(json.dumps({k:v for k,v in provenance.items() if k!='sources'},indent=2))
