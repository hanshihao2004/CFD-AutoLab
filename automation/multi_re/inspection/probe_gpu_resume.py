"""Compare interrupted/resumed Adam updates with continuous GPU execution."""
from pathlib import Path
import io,sys,json,fcntl
sys.path.insert(0,'/home/han123/CFD_AI/scripts/multi_re')
from common import *
gpu_environment()
import torch
torch.set_num_threads(2)
with (PHASE/'.gpu.lock').open('a+') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert torch.cuda.is_available()
    X,Y,_=load_dataset([100],'train')
    stats=torch.load(MODELS/'full_two/best.pth',map_location='cpu',weights_only=True)
    x=torch.as_tensor(X[:512],dtype=torch.float32,device='cuda');y=torch.as_tensor(Y[:512],dtype=torch.float32,device='cuda')
    x=(x-stats['x_mean'].cuda())/stats['x_std'].cuda();y=(y-stats['y_mean'].cuda())/stats['y_std'].cuda()
    torch.manual_seed(1337);torch.cuda.manual_seed_all(1337)
    a=model_class()().cuda();oa=torch.optim.Adam(a.parameters(),lr=.001)
    def update(model,opt,indices):
        opt.zero_grad(set_to_none=True);loss=torch.nn.functional.mse_loss(model(x[indices]),y[indices]);loss.backward();opt.step()
    update(a,oa,torch.arange(256,device='cuda'))
    buffer=io.BytesIO();torch.save(dict(model=a.state_dict(),optimizer=oa.state_dict(),cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state_all()),buffer)
    expected_indices=torch.randperm(512,device='cuda');update(a,oa,expected_indices)
    buffer.seek(0);checkpoint=torch.load(buffer,map_location='cpu',weights_only=True)
    b=model_class()().cuda();ob=torch.optim.Adam(b.parameters(),lr=.001)
    b.load_state_dict(checkpoint['model']);ob.load_state_dict(checkpoint['optimizer'])
    for values in ob.state.values():
        for key,value in values.items():
            if isinstance(value,torch.Tensor):values[key]=value.cuda()
    torch.set_rng_state(checkpoint['cpu_rng']);torch.cuda.set_rng_state_all(checkpoint['gpu_rng'])
    actual_indices=torch.randperm(512,device='cuda');assert torch.equal(expected_indices,actual_indices)
    update(b,ob,actual_indices)
    maximum=max(float((p-q).detach().abs().max().cpu()) for p,q in zip(a.parameters(),b.parameters()))
    assert maximum<2e-6,maximum
    result=dict(passed=True,device=torch.cuda.get_device_name(0),torch=torch.__version__,hip=torch.version.hip,
        checkpoint_weights_only_cpu_load=True,optimizer_device_migration=True,gpu_shuffle_sequence_restored=True,
        max_parameter_difference_continuous_vs_resumed=maximum,data='First512 actual training samples from Re100; functional test only, not a new scientific model or held-out evaluation.')
    writejson(PHASE/'inspection/gpu_resume_test.json',result);print(json.dumps(result,indent=2))
