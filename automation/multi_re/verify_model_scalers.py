from pathlib import Path
import argparse,sys,json
sys.path.insert(0,'/home/han123/CFD_AI/scripts/multi_re')
from common import *
import torch
p=argparse.ArgumentParser();p.add_argument('--phase',choices=['pilot','full'],default='pilot');a=p.parse_args()
runs=['pilot_three'] if a.phase=='pilot' else ['full_two','full_four','full_six'];report=[]
for run in runs:
    selection=json.loads((MODELS/run/'selection.json').read_text());cp=torch.load(MODELS/run/'best.pth',map_location='cpu',weights_only=True)
    X,Y,source=load_dataset(selection['train_Re'],'train')
    for k,expected in [('x_mean',X.mean(0)),('x_std',X.std(0)),('y_mean',Y.mean(0)),('y_std',Y.std(0))]:
        np.testing.assert_allclose(cp[k].numpy(),expected,rtol=1e-6,atol=1e-8)
    writejson(MODELS/run/'normalization.json',dict(fit_Re=selection['train_Re'],model_sha256=selection['model_sha256'],
        inputs=protocol()['model']['inputs'],outputs=protocol()['model']['outputs'],
        **{k:cp[k].numpy().tolist() for k in ['x_mean','x_std','y_mean','y_std']},
        forward='X_standard=(X-x_mean)/x_std; Y_physical=network(X_standard)*y_std+y_mean',
        pressure='Per-case zero-mean kinematic pressure; no reference pressure offset supplied to inference.'))
    history=list(__import__('csv').DictReader((RESULTS/'training'/run/'history.csv').open()))
    observed=[(float(r['val_loss']),int(r['epoch'])) for r in history if r['val_loss']!='']
    minimum=min(observed)
    assert minimum[1]==selection['best_epoch'] and abs(minimum[0]-selection['best_validation_loss'])<1e-14
    model=model_class()();model.load_state_dict(cp['model_state_dict']);model.eval()
    points=np.array([[.25,.25,2],[.5,.5,2],[.75,.75,2],[.25,.25,3],[.5,.5,3],[.75,.75,3]],dtype=np.float32)
    with torch.no_grad():y=model((torch.tensor(points)-cp['x_mean'])/cp['x_std'])*cp['y_std']+cp['y_mean']
    condition_effect=float((y[:3]-y[3:]).abs().max())
    assert condition_effect>1e-5,'Re feature has not produced a measurable conditional prediction'
    report.append(dict(run=run,normalization_train_only_verified=True,selected_epoch_is_validation_minimum=True,Re100_1000_max_prediction_difference=condition_effect))
writejson(RESULTS/'comparison'/(a.phase+'_scaler_verification.json'),report);print(json.dumps(report,indent=2))
