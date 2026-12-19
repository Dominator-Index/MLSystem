"""32 logical 1F1B stages on one GPU, over the official NanoGPT modules."""
from pathlib import Path
from collections import deque, defaultdict
import os,sys,time,csv,math,argparse
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent.parent/'compass'))
from lib.models.gptn import model
from lib.models.gptn.util import MultiHeadAttention
from lib.linalg.subspace import top_subspace
from references import FrescoReference
from lib.optim.base_optimizer import build_base_optimizer
from lib import correctors
from lib.correctors.fresco import Projection
import configs
import hashlib, json, random
from lib.optim.lr_schedule import adjust_learning_rate
from types import SimpleNamespace

def attention(self,x):
    b,t,c=x.shape
    def split(m):
        return m(x).view(b,t,self.n_head,self.head_size).transpose(1,2).bfloat16()
    out=F.scaled_dot_product_attention(split(self.c_q),split(self.c_k),split(self.c_v),is_causal=True)
    return self.proj(out.transpose(1,2).reshape(b,t,c).float())

@torch.no_grad()
def project(stages,refs,opt,update):
    groups=defaultdict(list)
    for stage,ref in zip(stages[:-1],refs):
        members={}
        for l in ref.linears:
            q=ref.summaries[l]
            q.popleft()
            if q:
                key=tuple(map(id,q))
                if key not in members:
                    members[key]=(torch.cat(list(q),1),ref.k2[l],[])
                members[key][-1].append(l)
        for c,k,layers in members.values():
            groups[(c.size(0),k,c.size(1)>k)].append((c,layers))
        ref.last=None
    plans=[]
    for (d,k,reduce),ls in groups.items():
        if reduce:
            width=max(c.size(1) for c,_ in ls)
            c=torch.stack([F.pad(c,(0,width-c.size(1))) for c,_ in ls])
            qs=top_subspace(c,k)
        else:
            buckets=defaultdict(list)
            for c,layers in ls:buckets[c.size(1)].append((c,layers))
            for entries in buckets.values():
                qs=torch.linalg.qr(torch.stack([c for c,_ in entries]))[0]
                plans.extend((l,q) for q,(_,layers) in zip(qs,entries) for l in layers)
            continue
        plans.extend((l,q) for q,(_,layers) in zip(qs,ls) for l in layers)
    # Same batched protection bases as Figure 2, actual COMPASS repository update.
    projections=[(Projection(l.weight, l.bias, q.shape[1]), q) for l,q in plans]
    for proj,q in projections:
        proj.before(q)
    opt.step()
    for proj,q in projections:
        update._project(proj,q)
    update.finish_step()

def batches(split,step):
    path=Path('/usr/data/fresco-owt-v1')/(split+'.bin')
    while not path.exists() or path.stat().st_size<(4096*(step+1)+1)*2:
        time.sleep(1)
    x=np.fromfile(path,dtype='<u2',count=4097,offset=step*8192)
    t=torch.from_numpy(x.astype('int64')).cuda(non_blocking=True)
    return t[:-1].view(8,512),t[1:]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--method',required=True,choices=['fresco','compass'])
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--steps',type=int,default=20000)
    parser.add_argument('--out',type=Path,default=ROOT/'results')
    args=parser.parse_args()
    out=args.out/args.method
    out.mkdir(parents=True,exist_ok=True)
    steps=args.steps
    print('setting up',args,torch.__version__,torch.cuda.get_device_name())
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    MultiHeadAttention.forward=attention
    layers=model(nn.CrossEntropyLoss(),50257,512)[:-1]
    stages=nn.ModuleList([l[0] for l in layers]).cuda()
    assert len(stages)==32
    print('parameters',sum(p.numel() for p in stages.parameters()))
    initial=hashlib.sha256()
    for p in stages.parameters():
        initial.update(p.detach().cpu().numpy().tobytes())
    hashes={'initial':initial.hexdigest(),'seed':args.seed}
    for split,count in [('train',20000),('valid',25)]:
        path=Path('/usr/data/fresco-owt-v1')/(split+'.bin')
        assert path.stat().st_size >= 2*(4096*count+1)
        hashes[split]=hashlib.sha256(path.read_bytes()).hexdigest()
    (out/'hashes.json').write_text(json.dumps(hashes,indent=2))
    print(hashes)
    refs=[]
    for i,stage in enumerate(stages[:-1]):
        ref=FrescoReference(.25)
        ref.bind(SimpleNamespace(modules=[stage],num_versions=32-i,stage=i))
        ref.initialize()
        refs.append(ref)
    peak=2e-3
    cfg=configs.OptimizerConfig(name='muon',momentum=.99,aux_beta1=.9,beta2=.999,aux_lr_scale=.15,ns_steps=5)
    opt=build_base_optimizer(cfg,peak,stages.parameters(),modules=[stages])
    assert len(opt.param_groups)==2 and opt.param_groups[0]['algorithm']=='muon'
    assert math.isclose(opt.param_groups[1]['lr'],3e-4)
    method=correctors.build(opt,[stages],32,**configs.method_slots(configs.MethodConfig(name=args.method)))
    update=method.update
    update.attach()  # The per-stage reference hooks above already capture the summaries.
    print(cfg,type(update).__name__)
    assert type(update).__name__.lower()==args.method+'projection'
    sched=SimpleNamespace(warmup_steps=3000,warmup_init=1e-7,min_lr_ratio=.1)
    print('waiting for OWT')
    queues=[deque() for _ in stages]
    ema=0.
    with open(out/'train.csv','x',buffering=1) as f:
        print('iteration,train_loss,ema,lr,peak_allocated_gib,aux_lr',file=f)
        # Wave b has forward b+31-i on stage i, then backward b from last to first.
        for b in range(-31,steps):
            torch.backends.cuda.matmul.allow_tf32=True
            for i in reversed(range(32)):
                mb=b+31-i
                if not 0<=mb<steps:continue
                if i==0:
                    x=batches('train',mb)[0]
                else:
                    prev=queues[i-1][-1]
                    assert prev[0]==mb
                    x=prev[-1].detach().requires_grad_()
                # Saved weight views share parameter storage. Backward reads
                # the current weights; other saved tensors stay at forward time.
                with torch.autograd.graph.saved_tensors_hooks(lambda a:a.detach(),lambda a:a):
                    y=stages[i](x)
                queues[i].append((mb,x,y))
            if b<0:
                if b%8==0:print('filling',b,torch.cuda.max_memory_allocated()/2**30,opt.param_groups[1]['lr'])
                continue
            opt.zero_grad(set_to_none=True)
            target=batches('train',b)[1]
            for i in reversed(range(32)):
                idx,x,y=queues[i].popleft()
                assert idx==b
                if i==31:
                    loss=F.cross_entropy(y.view(-1,50257),target)
                    loss.backward()
                else:
                    y.backward(dy)
                if i:dy=x.grad
                torch.nn.utils.clip_grad_norm_(stages[i].parameters(),1.)
            torch.backends.cuda.matmul.allow_tf32=False
            lr=adjust_learning_rate(method,sched,peak,b,20000)
            project(stages,refs,opt,update)
            val=loss.item()
            if not math.isfinite(val):raise FloatingPointError(b)
            ema=.97*ema+.03*val
            row=(b+1,val,ema/(1-.97**(b+1)),lr,torch.cuda.max_memory_allocated()/2**30,opt.param_groups[1]['lr'])
            print(*row,sep=',',file=f)
            if b<3 or (b+1)%100==0:print(*row)
            if (b+1)%2000==0 or b+1==steps:
                torch.save({'step':b+1,'weights':stages.state_dict()},out/'weights.tmp')
                os.replace(out/'weights.tmp',out/'weights.pt')
    stages.eval()
    losses=[]
    with torch.no_grad():
        for j in range(25):
            x,t=batches('valid',j)
            for stage in stages:x=stage(x)
            losses.append(F.cross_entropy(x.view(-1,50257),t).item())
    print('valid',np.mean(losses))
    np.savetxt(out/'validation.csv',losses,header='loss')
if __name__=='__main__':main()
