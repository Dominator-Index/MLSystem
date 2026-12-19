"""Plot results of check_fresco.py."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
with (root / 'results.csv').open() as f:
    rows = list(csv.DictReader(f))

def values(mode, stages, key, alpha='0.25'):
    a = [float(r[key]) for r in rows if int(r['stages']) == stages and
         r['mode'] == mode and r['alpha'] in ('',alpha)]
    assert len(a) == 5
    return np.mean(a), np.std(a, ddof=1)

fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
colors = ['#a45127','#185d99','#168166']
modes = ['plain','exact','official']
for ax, key, title in zip(axes, ['keep','grad_error','mse'],
                          ['First layer update retained (%)','Gradient error vs. replay (%)','Held-out MSE at step 128']):
    for color, mode in zip(colors,modes):
        stats = [values(mode,p,key) for p in (2,4,8)]
        mean, sd = np.array(stats).T * (1 if key=='mse' else 100)
        ax.errorbar([0,1,2],mean,sd,marker='o',lw=2,capsize=3,color=color)
    ax.set_xticks([0,1,2],['2','4','8'])
    ax.set_xlim(-.16,2.16)
    ax.set_xlabel('Pipeline stages')
    ax.set_title(title,fontsize=11)
    ax.spines[['right','top']].set_visible(False)
    ax.grid(axis='y',alpha=.2)
fig.legend(['No projection','Full span','Fresco reference (25%)'],loc='upper center',ncol=3,frameon=False)
fig.tight_layout(rect=(0,0,1,.89))
fig.savefig(root/'depth.png',dpi=165)
for a in ('0.0625','0.125','0.25','0.5','0.75','1.0'):
    print(a,*(tuple(round(v,6) for v in values('official',8,k,a)) for k in ('keep','grad_error','mse')))
