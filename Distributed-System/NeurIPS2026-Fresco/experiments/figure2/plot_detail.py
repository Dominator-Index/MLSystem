"""Companion plot for the completed paired run. Leave loss.pdf unchanged."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
root = Path(__file__).resolve().parent / 'results'
a,b = [np.loadtxt(root / r / 'train.csv', skiprows=1, delimiter=',') for r in ('fresco','ortho')]
n = 20000
for run in (a,b):
    np.testing.assert_array_equal(run[:,0], np.arange(1,n+1))
    assert np.isfinite(run[:,1]).all()
window = 500
mid = n//2
colors = ['#165F97','#C04D19']
ink = '#152937'
muted = '#466074'
mpl.rcParams.update({'font.size':10, 'axes.labelcolor':muted,'text.color':ink,
    'xtick.color':muted,'ytick.color':muted,'pdf.fonttype':42})
fig = plt.figure(figsize=(11.4,6.9),facecolor='white')
gs = fig.add_gridspec(2,2,left=.079,right=.947,bottom=.14,top=.772,
        height_ratios=[1.65,1],hspace=.53,wspace=.22)
left,right,lower = fig.add_subplot(gs[0,0]),fig.add_subplot(gs[0,1]),fig.add_subplot(gs[1,:])
fig.text(.079,.931,'OpenWebText   /   NanoGPT-95M',weight='bold',fontsize=18)
fig.text(.079,.885,'32 logical stages     •     4,096 tokens per step     •     seed 0     •     20,000 steps',color=muted)
for ax in (left,right,lower):
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#dce5eb', lw=.7)
    ax.spines[['right','top','left']].set_visible(False)
    ax.spines['bottom'].set_color('#b8c9d5')
    ax.tick_params(length=0,pad=6)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p: f'{v/1000:g}k' if v else '0'))
    ax.set_xlim(0,n)
    ax.set_xticks(np.arange(0,n+1,5000))
left.set_title('A   Full run',loc='left',weight='bold',pad=11)
right.set_title('B   Second half, expanded scale',loc='left',weight='bold',pad=11)
left.set_ylabel('Training loss')
left.set_ylim(4.5,11.3)
left.set_yticks([5,6,7,8,9,10,11])
left.axvspan(mid,n,color='#eff5f8')
right.set_xticks(np.arange(mid,n+1,2000))
right.set_xlim(mid,n+1600)
right.set_ylim(4.79,5.405)
right.set_yticks(np.arange(4.8,5.41,.1))
for r,c,label in zip([a,b],colors,['Fresco','Fresco + one projected step']):
    y = np.cumsum(np.r_[0.,r[:,1]])
    x = r[:,0].astype(int)
    prior = np.maximum(0,x-window)
    avg = (y[x]-y[prior])/(x-prior)
    left.plot(x,avg,color=c,lw=1.6,label=label)
    right.plot(x[mid:],avg[mid:],color=c,lw=1.6)
    right.scatter([n],avg[-1:],color=c,s=18)
    right.text(n+180,avg[-1],f'{avg[-1]:.3f}',va='center',color=c,weight='bold')
fig.legend(*left.get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.964,.968),frameon=False)
gap=(a[:,1]-b[:,1]).reshape(-1,window).mean(1)
lower.set_title('C   Loss reduction per 500-step block   (Fresco minus projected step)',loc='left',weight='bold',pad=12)
lower.set_xticks(np.arange(0,n+1,2000))
lower.bar(np.arange(250,n,500),gap,width=435,color=['#85a9ae']*20+['#14786e']*20)
lower.axhline(0,color=ink,lw=.7)
lower.set_ylim(min(-.003,gap.min()-.004),max(.16,gap.max()*1.08))
lower.set_yticks([0,.05,.10,.15])
lower.set_ylabel('Loss reduction')
lower.set_xlabel('Training step',labelpad=6)
lower.text(.99,.94,f'Mean reduction in second half   {gap[20:].mean():.4f}',ha='right',va='top',transform=lower.transAxes,color='#12675d',weight='bold')
fig.text(.079,.028,'A–B show the trailing 500-step mean (all available steps at the start). C uses non-overlapping blocks. Positive bars favor the projected step.',fontsize=9,color=muted)
for ext in ('pdf','png'):
    fig.savefig(root/('loss_detail.'+ext),dpi=200)
