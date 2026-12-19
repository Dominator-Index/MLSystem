"""Render matched loss curves from the two append-only logs."""
import csv,os,time,json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
base=Path(__file__).resolve().parent/'results'
runs=['fresco','ortho']
colors=['#17679c','#c75327']
labels=['Fresco','Fresco + 1 projected step']
def series(name):
    with (base/name/'train.csv').open() as f:
        data=[(int(r[0]),float(r[1]),float(r[2])) for r in list(csv.reader(f))[1:] if len(r)==5]
    a=np.asarray(data)
    assert len(a) and np.array_equal(a[:,0],np.arange(1,len(a)+1)) and np.isfinite(a).all()
    return a

def plot():
    data=[series(name) for name in runs]
    n=min(map(len,data))
    a,b=[r[:n] for r in data]
    assert a[0,1]==b[0,1]
    fig,(ax,delta)=plt.subplots(2,1,figsize=(9,5.9),height_ratios=(3,1),sharex=True)
    fig.subplots_adjust(top=.81,bottom=.115,left=.12,right=.96,hspace=.18)
    fig.text(.12,.93,'OpenWebText   /   NanoGPT-95M',fontsize=16,weight='bold')
    fig.text(.12,.875,f'32 logical stages    •    4,096 tokens / iteration    •    seed 0    •    matched through {n:,} / 20,000',color='#546677',fontsize=10)
    for r,c,l in zip([a,b],colors,labels):
        ax.plot(r[:,0],r[:,1],lw=.55,alpha=.13,color=c,rasterized=True)
        ax.plot(r[:,0],r[:,2],lw=1.8,color=c,label=l)
    ax.set_ylabel('Train loss (EMA 0.97)')
    ax.legend(frameon=False,fontsize=10)
    d=b[:,2]-a[:,2]
    delta.axhline(0,color='#6b7686',lw=.9)
    delta.plot(a[:,0],d,color='#51478c',lw=1)
    delta.set_ylabel('Δ EMA')
    delta.set_xlabel('Iteration')
    delta.text(.99,.92,'Below zero favors the projected step',transform=delta.transAxes,ha='right',va='top',fontsize=8,color='#37365d',bbox={'facecolor':'white','alpha':.85,'edgecolor':'none'})
    for p in [ax,delta]:
        p.spines[['top','right']].set_visible(False)
        p.grid(axis='y',color='#dae1e7',linewidth=.6)
        p.margins(x=.005)
        p.xaxis.set_major_locator(MaxNLocator(nbins=8,integer=True))
    delta.yaxis.set_major_locator(MaxNLocator(nbins=4))
    for ext in ('png','pdf'):
        out=base/('loss.'+ext)
        fig.savefig(base/('next.'+ext),dpi=170)
        os.replace(base/('next.'+ext),out)
    plt.close(fig)
    metrics={'iterations':dict(zip(runs,map(len,data))),'matched':n,'ema_delta':float(d[-1]),'window':min(500,n)}
    for label,r in zip(runs,[a,b]):
        metrics[label]={'ema':float(r[-1,2]),'mean_loss_last_window':float(r[-500:,1].mean())}
        valid=base/label/'validation.csv'
        if valid.exists() and len(valid.read_text().splitlines())==26:
            metrics[label]['val_loss']=float(np.loadtxt(valid).mean())
    (base/'summary.tmp').write_text(json.dumps(metrics,indent=2)+'\n')
    os.replace(base/'summary.tmp',base/'summary.json')
    print(metrics)
    return all('val_loss' in metrics[r] for r in runs)
if __name__=='__main__':
    while True:
        if plot() or '--watch' not in sys.argv:break
        time.sleep(60)
