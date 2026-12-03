import os
os.environ['HSA_ENABLE_DXG_DETECTION']='1'
os.environ['LD_LIBRARY_PATH']='/opt/rocm/lib:/usr/lib/wsl/lib'+(':'+os.environ['LD_LIBRARY_PATH'] if os.environ.get('LD_LIBRARY_PATH') else '')
import torch,json,time,subprocess
from pathlib import Path
torch.set_num_threads(2)
assert torch.cuda.is_available(),'ROCm GPU required'
torch.manual_seed(20261121)
cpu=torch.nn.Sequential(torch.nn.Linear(3,128),torch.nn.ReLU(),torch.nn.Linear(128,128),torch.nn.ReLU(),torch.nn.Linear(128,3))
gpu=torch.nn.Sequential(torch.nn.Linear(3,128),torch.nn.ReLU(),torch.nn.Linear(128,128),torch.nn.ReLU(),torch.nn.Linear(128,3)).cuda()
gpu.load_state_dict(cpu.state_dict());x=torch.randn(4096,3);ref=cpu(x).detach();pred=gpu(x.cuda());difference=float((pred.cpu()-ref).abs().max())
assert difference<1e-4,difference
optimizer=torch.optim.Adam(gpu.parameters(),lr=.001);start=time.time()
for step in range(50):
    optimizer.zero_grad();loss=(gpu(x.cuda())**2).mean();loss.backward();optimizer.step()
torch.cuda.synchronize();assert torch.isfinite(loss)
report=dict(torch=torch.__version__,hip=torch.version.hip,available=True,device=torch.cuda.get_device_name(0),device_count=torch.cuda.device_count(),
    forward_max_absolute_cpu_gpu_difference=difference,forward_backward_adam_steps=50,seconds=time.time()-start,final_loss=float(loss.detach().cpu()),max_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
    configuration='HSA_ENABLE_DXG_DETECTION=1; LD_LIBRARY_PATH=/opt/rocm/lib:/usr/lib/wsl/lib; process-only, no installation changes',
    source='https://github.com/ROCm/librocdxg')
root=Path('/home/han123/CFD_AI/automation/multi_re/inspection');(root/'gpu_probe.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
