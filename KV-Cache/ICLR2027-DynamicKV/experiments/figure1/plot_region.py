"""Plot an unsmoothed local window of one region's measured attention share."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    base = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, default=base/'results/aime24-I-15/attention.npz')
    p.add_argument('--region', type=int, default=4)
    p.add_argument('--start', type=int, default=6000)
    p.add_argument('--end', type=int, default=10000)
    p.add_argument('--output', type=Path, default=base/'figures')
    a = p.parse_args()
    d = np.load(a.input)
    keep = (d['ends'] >= a.start) & (d['ends'] <= a.end)
    x, y = d['ends'][keep], d['share'][keep, a.region]
    if len(x) < 2:
        raise ValueError('Need at least two measured windows in the requested range')
    a.output.mkdir(parents=True, exist_ok=True)
    name = f'region-{a.region}-{a.start}-{a.end}'
    with plt.rc_context({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42}):
        fig, ax = plt.subplots(figsize=(5.0, 2.9), layout='constrained')
        ax.plot(x/1000, y, color='#263746', linewidth=1.2,
                marker='o', markersize=3, markerfacecolor='#e87919', markeredgewidth=0)
        ax.set(xlim=(a.start/1000, a.end/1000), ylim=(0, max(y)*1.15),
               xlabel='Decoded tokens (k)', ylabel='Attention share (%)',
               title=f'AIME24 I-15 · Region {a.region}')
        ax.grid(axis='y', alpha=.18, linewidth=.6)
        for extension in ['png', 'pdf']:
            fig.savefig(a.output/f'{name}.{extension}', dpi=220)
        plt.close(fig)
    np.savetxt(a.output/f'{name}.csv', np.column_stack([x,y]), delimiter=',',
               header='decoded_tokens,attention_share_percent', comments='', fmt=['%d','%.8f'])
    print(f'Saved {name}: {len(x)} observations, {y.min():.4f}%–{y.max():.4f}%')


if __name__ == '__main__':
    main()
