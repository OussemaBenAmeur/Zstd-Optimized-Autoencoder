import sys,time,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from zae.model import AutoEncoder
from zae.losses import ZstdSizeLoss
from zae.data import TrainingCrops

torch.set_num_threads(4)
torch.manual_seed(0)
assert torch.cuda.is_available(),'CUDA is unavailable'
p=Path('checkpoints/baseline_v3_best_step29000.pt')
ck=torch.load(p,map_location='cpu',weights_only=False)
print('checkpoint_sha256',hashlib.sha256(p.read_bytes()).hexdigest(),flush=True)
scales=json.loads(Path('experiments/baseline_v3/evaluation/quantization.json').read_text())['scales']
model=AutoEncoder(**ck['model_config']).cuda().to(memory_format=torch.channels_last)
model.load_state_dict(ck['model'])
loss_fn=ZstdSizeLoss(scales,127,OmegaConf.create(ck['config']['zstd']),directions=16)
step=loss_fn.scales.cuda()
paths=[Path(p) for p in ck['manifest']['train']]
ds=TrainingCrops(paths,256,8,0,True)
x=torch.stack([ds[i] for i in range(8)]).cuda().contiguous(memory_format=torch.channels_last)
opt=torch.optim.Adam(model.parameters(),lr=1e-4)
results={}
for arm,weight in [('A',0),('B',1e-4)]:
    times=[]
    torch.cuda.reset_peak_memory_stats()
    for i in range(7):
        torch.cuda.synchronize(); start=time.perf_counter()
        opt.zero_grad(set_to_none=True)
        z=model.encode(x)
        noisy=z+(torch.rand_like(z)-.5)*step
        mse=F.mse_loss(model.decode(noisy),x)
        rate=loss_fn(z if weight else z.detach(),256,256)
        (mse+weight*rate).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
        opt.step();torch.cuda.synchronize()
        if i>=2:times.append(time.perf_counter()-start)
    results[arm]={'seconds_per_step':sum(times)/len(times),'peak_vram_gib':torch.cuda.max_memory_allocated()/2**30}
print(json.dumps(results,indent=2),flush=True)
Path('experiments/zstd_actual_size/benchmark.json').write_text(json.dumps(results,indent=2)+'\n')
