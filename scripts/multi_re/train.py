"""GPU-first MLP with condition-exclusive validation, immutable run IDs and resume."""
import argparse,csv,os,sys,time,random,json,math,shutil,fcntl
from pathlib import Path
from common import *
gpu_environment()
import torch
def atomic_torch(path,value):
    tmp=path.with_suffix('.tmp');torch.save(value,tmp);tmp.replace(path)
def train(name,phase='pilot',resume=False):
    cfg=protocol();seed=cfg['optimization']['seed'];settings=cfg['optimization']
    selected=cfg['pilot']['train'] if phase=='pilot' else cfg['ablations'][name]
    run_name='pilot_three' if phase=='pilot' else 'full_'+name
    out=MODELS/run_name;logs=RESULTS/'training'/run_name
    if out.exists() and not resume:raise FileExistsError(f'Existing run {out}; use --resume or a new configured experiment')
    out.mkdir(parents=True,exist_ok=True);logs.mkdir(parents=True,exist_ok=True)
    configuration=dict(protocol_sha256=sha(PROTOCOL),train_Re=selected,validation_Re=cfg['split']['validation'],model=cfg['model'],optimization=settings,phase=phase)
    signature=hashlib.sha256(json.dumps(configuration,sort_keys=True).encode()).hexdigest()
    if (out/'config.json').exists():assert json.loads((out/'config.json').read_text())==configuration
    else:writejson(out/'config.json',configuration)
    if (out/'selection.json').exists():
        record=json.loads((out/'selection.json').read_text());assert record['config_sha256']==signature and record['model_sha256']==sha(out/'best.pth');print('Already selected',run_name,flush=True);return record
    torch.set_num_threads(settings['cpu_threads']);torch.set_num_interop_threads(1)
    try:
        cpus=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,set(cpus[1:3] if len(cpus)>=3 else cpus));os.nice(10)
    except AttributeError:pass
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True,warn_only=True)
    if not torch.cuda.is_available():raise RuntimeError('ROCm GPU unavailable; run GPU probe before training. CPU fallback requires explicit configuration change.')
    device=torch.device('cuda:0')
    X,Y,train_sources=load_dataset(selected,'train');XV,YV,validation_sources=load_dataset(cfg['split']['validation'],'validation')
    xm=X.mean(0);xs=X.std(0);ym=Y.mean(0);ys=Y.std(0);assert np.all(xs>0) and np.all(ys>0)
    # Validation targets use TRAIN normalisation, never their own statistics.
    tx=torch.tensor((X-xm)/xs,dtype=torch.float32,device=device);ty=torch.tensor((Y-ym)/ys,dtype=torch.float32,device=device)
    vx=torch.tensor((XV-xm)/xs,dtype=torch.float32,device=device);vy=torch.tensor((YV-ym)/ys,dtype=torch.float32,device=device)
    model=model_class()().to(device);optimizer=torch.optim.Adam(model.parameters(),lr=settings['lr'],weight_decay=settings['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=settings['epochs'],eta_min=settings['min_lr'])
    meanstd={k:torch.tensor(v,dtype=torch.float32) for k,v in dict(x_mean=xm,x_std=xs,y_mean=ym,y_std=ys).items()}
    writejson(out/'data_manifest.json',dict(train=train_sources,validation=validation_sources,benchmark_read=False,normalization_fit_only=selected,samples_per_condition=len(X)//len(selected)))
    latest=out/'latest.pth';best=math.inf;best_epoch=0;start_epoch=1;history=[];elapsed_before=0.
    if latest.exists():
        old=torch.load(latest,map_location='cpu',weights_only=True);assert old['config_sha256']==signature
        model.load_state_dict(old['model_state_dict']);optimizer.load_state_dict(old['optimizer']);scheduler.load_state_dict(old['scheduler'])
        for state in optimizer.state.values():
            for key,value in state.items():
                if isinstance(value,torch.Tensor):state[key]=value.to(device)
        torch.set_rng_state(old['cpu_rng']);torch.cuda.set_rng_state_all(old['gpu_rng'])
        best=old['best'];best_epoch=old['best_epoch'];start_epoch=old['epoch']+1;history=old['history'];elapsed_before=old['elapsed_seconds']
    start=time.time();state_path=logs/'status.json'
    def checkpoint(epoch):
        atomic_torch(latest,dict(model_state_dict=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),config_sha256=signature,
            epoch=epoch,best=best,best_epoch=best_epoch,history=history,cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state_all(),elapsed_seconds=elapsed_before+time.time()-start))
    last_finished=start_epoch-1
    try:
        for epoch in range(start_epoch,settings['epochs']+1):
            model.train();indices=torch.randperm(len(tx),device=device);loss_sum=torch.zeros((),device=device)
            for batch in indices.split(settings['batch_size']):
                optimizer.zero_grad(set_to_none=True);loss=torch.nn.functional.mse_loss(model(tx[batch]),ty[batch]);loss.backward();optimizer.step()
                loss_sum+=loss.detach()*len(batch)
            scheduler.step();train_loss=float((loss_sum/len(tx)).cpu());assert math.isfinite(train_loss)
            val_loss=None
            if epoch==1 or epoch%settings['validation_every']==0:
                model.eval()
                with torch.no_grad():
                    total=torch.zeros((),device=device)
                    for xx,yy in zip(vx.split(settings['batch_size']),vy.split(settings['batch_size'])):total+=torch.nn.functional.mse_loss(model(xx),yy,reduction='sum')
                    val_loss=float((total/vy.numel()).cpu())
                assert math.isfinite(val_loss)
                if val_loss<best:
                    best=val_loss;best_epoch=epoch
                    atomic_torch(out/'best.pth',dict(model_state_dict=model.state_dict(),**meanstd,epoch=epoch,best_validation_loss=best,config_sha256=signature,
                        train_Re=selected,validation_Re=cfg['split']['validation'],inputs=3,hidden=cfg['model']['hidden'],activation='ReLU'))
            history.append(dict(epoch=epoch,train_loss=train_loss,val_loss=val_loss,lr=optimizer.param_groups[0]['lr']))
            last_finished=epoch
            if epoch==1 or epoch%25==0:
                checkpoint(epoch)
                with (logs/'history.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(history[0]));w.writeheader();w.writerows(history)
                writejson(state_path,dict(state='training',epoch=epoch,best_epoch=best_epoch,best_validation_loss=best,device=torch.cuda.get_device_name(0),elapsed_seconds=elapsed_before+time.time()-start))
                print(f'{run_name} epoch={epoch} train={train_loss:.6g} best_val={best:.6g}@{best_epoch}',flush=True)
            if epoch-best_epoch>=settings['patience']:break
        checkpoint(last_finished)
        with (logs/'history.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(history[0]));w.writeheader();w.writerows(history)
        record=dict(state='selected',run=run_name,config_sha256=signature,model_sha256=sha(out/'best.pth'),train_Re=selected,validation_Re=cfg['split']['validation'],
            best_epoch=best_epoch,best_validation_loss=best,epochs_finished=last_finished,device=torch.cuda.get_device_name(0),hip=torch.version.hip,torch_version=torch.__version__,
            seed=seed,elapsed_seconds=elapsed_before+time.time()-start,peak_gpu_allocated=torch.cuda.max_memory_allocated(),selected_without_benchmark=True)
        writejson(out/'selection.json',record);writejson(state_path,record);print(json.dumps(record,indent=2),flush=True);return record
    except BaseException:
        # Only epoch-boundary snapshots are resumable; incomplete epoch is not saved.
        writejson(state_path,dict(state='interrupted_or_failed',latest_saved_epoch=(torch.load(latest,map_location='cpu',weights_only=True)['epoch'] if latest.exists() else 0),last_finished_epoch=last_finished))
        raise
def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['pilot','full'],default='pilot');p.add_argument('--experiment',choices=['two','four','six'],default='six');p.add_argument('--resume',action='store_true');a=p.parse_args()
    with (PHASE/'.gpu.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another multi-Re GPU job is running')
        train(a.experiment,a.phase,a.resume)
if __name__=='__main__':main()
