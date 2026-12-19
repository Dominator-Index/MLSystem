import torch as t,time
t.set_num_threads(2)
x=t.randn(31,385,96,device='cuda')
for fn in [lambda x:t.linalg.qr(x)[0],lambda x:t.geqrf(x),lambda x:t.linalg.cholesky_ex(x.mT@x)[0]]:
 for a in [x,t.randn(31,1537,96,device='cuda')]:
  try:
   s=t.cuda.Stream()
   with t.cuda.stream(s):
    fn(a);fn(a);fn(a)
    t.cuda.synchronize()
    g=t.cuda.CUDAGraph()
    with t.cuda.graph(g,stream=s): q=fn(a)
    t.cuda.synchronize(); st=time.time()
    for j in range(15):g.replay()
    t.cuda.synchronize();print(a.shape,(time.time()-st)/15)
  except Exception as e:print(str(e)[:200])
