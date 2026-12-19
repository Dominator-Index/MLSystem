"""Frozen checkpoint diagnostic. No training state is changed."""
from train import *
from lib.optim.muon import newton_schulz
from lib.correctors.compass import muon_correction
torch.manual_seed(0)
torch.set_num_threads(2)
MultiHeadAttention.forward=attention
net=nn.Sequential(*(l[0] for l in model(nn.CrossEntropyLoss(),50257,512)[:-1])).cuda()
ck=torch.load('results/compass/weights.pt',map_location='cpu',weights_only=True)
print(ck['step'])
net.load_state_dict(ck['weights'])
net.eval()
layers=[l for n,l in net.named_modules() if n.endswith(('sa.c_q','sa.c_k','sa.c_v')) and int(n.split('.')[0])<31]
xs={}
def hook(l,inp):xs[l]=inp[0].detach().flatten(0,1)
handles=[l.register_forward_pre_hook(hook) for l in layers]
def loss(b):
    x,t=batches('train',b)
    return F.cross_entropy(net(x).view(-1,50257),t)
with torch.no_grad():print('B',loss(2001).item())
for h in handles:h.remove()
a=loss(2000)
a.backward()
for stage in net:torch.nn.utils.clip_grad_norm_(stage.parameters(),1.)
@torch.no_grad()
def run():
    qs={}
    for l in layers[::3]:
        x=xs[l]
        qs[x.data_ptr()]=torch.linalg.eigh(x.T@x)[1][:,-x.size(1)//4:].contiguous()
    for mode in ['ns','polar']:
        stats=[];params=[]
        for l in layers:
            x=xs[l];q=qs[x.data_ptr()]
            m=l.weight.grad*.0199
            if mode=='ns':o=newton_schulz(m,5)
            else:
                u,s,v=torch.linalg.svd(m,full_matrices=False)
                o=u@v
            d=-.00133337*(o+.01*l.weight)
            c=d@q
            f=d-c@q.T
            r=muon_correction(c,q,m,o,1e-6)
            h=o.T@m+1e-6*torch.eye(m.size(1),device=m.device)
            def j(t):return (((t-d)@h)*(t-d)).sum()
            stats.append(torch.stack([j(f),j(f+r),((f+r)@q).norm()/(f+r).norm(),(x@f.T).square().sum(),(x@(f+r).T).square().sum(),r.norm()/f.norm(),(h-h.T).norm()/h.norm()]))
            params.append((l.weight,l.weight.clone(),f,r))
        z=torch.stack(stats)
        print(mode,len(layers), 'Jratio',float(z[:,1].sum()/z[:,0].sum()),'leak_max',float(z[:,2].max()),'drift_ratio',float((z[:,4].sum()/z[:,3].sum()).sqrt()),'correction_med',float(z[:,5].median()),'asym_med',float(z[:,6].median()))
        for scale in [0.,.25,1.]:
            for p,w,f,r in params:p.copy_(w+f+scale*r)
            print(mode,scale,[round(loss(b).item(),7) for b in [2000,2001,2002,2003]])
        for p,w,f,r in params:p.copy_(w)
run()
