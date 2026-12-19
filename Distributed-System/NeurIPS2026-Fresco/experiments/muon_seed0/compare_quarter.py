"""Compare matched iterations of the three Muon runs."""
import csv,json,os,time
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

os.chdir(Path(__file__).resolve().parent)
paths=[Path(s) for s in ('results/fresco','results/compass','quarter/compass')]
labels=['FRESCO','COMPASS × 1','COMPASS × 0.25']
colors=['#21618c','#c95629','#00846c']
assert len({(p/'hashes.json').read_bytes() for p in paths})==1

def read(p):
    with (p/'train.csv').open() as f:
        rows=np.array([list(map(float,r)) for r in list(csv.reader(f))[1:] if len(r)==6])
    assert np.isfinite(rows).all() and np.array_equal(rows[:,0],np.arange(1,len(rows)+1))
    return rows

def plot():
    data=list(map(read,paths))
    n=min(map(len,data))
    a=data[0][:n]
    fig,(ax,delta)=plt.subplots(2,1,figsize=(9,6),height_ratios=[2,1],sharex=True,layout='constrained')
    ax.set_title(f'Muon + AdamW   /   NanoGPT-95M   /   seed 0   /   {n:,} matched steps',loc='left')
    stats={'matched':n,'window':min(500,n)}
    for label,color,t in zip(labels,colors,data):
        r=t[:n]
        assert np.array_equal(r[:,[3,5]],a[:,[3,5]]) and r[0,1]==a[0,1]
        ax.plot(r[:,0],r[:,2],color=color,label=label,lw=1.6)
        delta.plot(r[:,0],r[:,2]-a[:,2],color=color,lw=1.25)
        stats[label]=dict(step=len(t),ema=r[-1,2],mean=r[-500:,1].mean(),gap=(r[-500:,1]-a[-500:,1]).mean())
    ax.legend(frameon=False)
    ax.set_ylabel('Train loss (EMA 0.97)')
    delta.set_ylabel('EMA minus FRESCO')
    delta.set_xlabel('Iteration')
    for p in (ax,delta):
        p.grid(axis='y',alpha=.22)
        p.spines[['top','right']].set_visible(False)
    for ext in ('png','pdf'):
        fig.savefig('quarter/next.'+ext,dpi=160)
        os.replace('quarter/next.'+ext,'quarter/loss.'+ext)
    plt.close(fig)
    Path('quarter/summary.json').write_text(json.dumps(stats,indent=2))
    return n

while plot()<20000:
    time.sleep(60)
