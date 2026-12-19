"""Check results from the matched 40-step, end-to-end runs."""
from pathlib import Path
import torch,numpy as np

torch.set_num_threads(2)
a,b=[Path('smoke')/name for name in ['fresco','compass']]
assert (a/'hashes.json').read_bytes()==(b/'hashes.json').read_bytes()
traces=[]
for folder in (a,b):
    train=np.loadtxt(folder/'train.csv',skiprows=1,delimiter=',')
    valid=np.loadtxt(folder/'validation.csv')
    assert train.shape==(40,6) and np.isfinite(train).all()
    assert np.allclose(train[:,5],train[:,3]*.15,atol=0)
    assert valid.shape==(25,) and np.isfinite(valid).all()
    ckpt=torch.load(folder/'weights.pt',map_location='cpu',weights_only=True)
    assert ckpt['step']==40 and all(torch.isfinite(p).all() for p in ckpt['weights'].values())
    print(folder,train[0,1],train[-1,1],valid.mean())
    traces.append(train)
x,y=traces
assert x[0,1]==y[0,1] and np.array_equal(x[:,3],y[:,3]) and np.any(x[:,1]!=y[:,1])
