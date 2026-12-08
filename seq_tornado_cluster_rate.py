"""Does firing rate predict per-cluster stim / choice sensitivity (stage RM)?

Per Rastermap cluster (all 100): median firing rate of its units (stack 'fr',
mean count per 12.5 ms bin, x 80 -> Hz) against the stage RM excess (`*_amp`,
real minus shuffle-mean distance, window mean) and BH q (over 100 clusters).
Spearman rho over the 100 clusters, and within the 25 sparse clusters.

    /Users/ariliu/opt/anaconda3/envs/iblenv/bin/python seq_tornado_cluster_rate.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import seq_detect_stages as ST

SEL = Path.home() / 'Downloads/ONE/alyx.internationalbrainlab.org/dmn/res/sensitivity_standard_rm100/stageRM/select_rm'
OUT = Path(__file__).parent / 'journals/figs/seq_tornado_sensitivity'
TESTS = [('S_stim', 'stim L vs R (stim 0-80 ms)'), ('choice_stim', 'choice L vs R (stim 0-150 ms)'),
         ('choice_move', 'choice L vs R (move -150-0 ms)')]

d = pd.read_csv(SEL / 'clusters.csv').set_index('cluster')
raw = np.load(ST.STACK, allow_pickle=True).flat[0]
lab, fr = np.asarray(raw['rm_labels']), np.asarray(raw['fr']) * 80
rate = pd.Series({c: np.median(fr[lab == c]) for c in d.index})
grp = pd.Series({c: 'sparse' if c in ST.SPARSE else 'dense' if c in ST.DENSE else 'other' for c in d.index})
col = {'sparse': ST.COL['sparse'], 'dense': ST.COL['dense'], 'other': '0.7'}

res = {'median_rate_hz': {g: [float(rate[grp == g].min()), float(rate[grp == g].median()),
                              float(rate[grp == g].max())] for g in col}}
fig, axs = plt.subplots(2, 3, figsize=(13, 7.5))
for j, (t, title) in enumerate(TESTS):
    amp, q = d[f'{t}_amp'], d[f'{t}_q']
    for i, (y, ylab) in enumerate(((amp, 'excess (real - shuffle mean)'), (-np.log10(q), '-log10 BH q'))):
        ax = axs[i, j]
        for g in ('other', 'sparse', 'dense'):
            m = grp == g
            ax.scatter(rate[m], y[m], s=18, c=col[g], label=g, edgecolor='none', alpha=0.9)
        if i == 1:
            ax.axhline(2, color='k', lw=0.6, ls=':')
        ax.set_xscale('log')
        ax.set_xlabel('cluster median firing rate (Hz)')
        ax.set_ylabel(ylab)
        r_all = spearmanr(rate, y)
        r_sp = spearmanr(rate[grp == 'sparse'], y[grp == 'sparse'])
        ax.text(0.02, 0.97, f'all 100: rho {r_all[0]:.2f}, p {r_all[1]:.2g}\n'
                f'sparse 25: rho {r_sp[0]:.2f}, p {r_sp[1]:.2g}', transform=ax.transAxes, va='top', fontsize=8)
        if i == 0:
            ax.set_title(title, fontsize=10)
        ax.spines[['top', 'right']].set_visible(False)
        res[f'{t}|{"excess" if i == 0 else "q"}'] = dict(rho_all=float(r_all[0]), p_all=float(r_all[1]),
                                                         rho_sparse=float(r_sp[0]), p_sparse=float(r_sp[1]))
axs[0, 0].legend(fontsize=8, frameon=False, loc='center right')
fig.suptitle('Stage RM per-cluster sensitivity vs firing rate (dotted: q = .01)', fontsize=11)
fig.tight_layout()
fig.savefig(OUT / 'seq_tornado_cluster_rate.png', dpi=150)
json.dump(dict(res, rate={int(c): float(v) for c, v in rate.items()}),
          open(OUT / 'seq_tornado_cluster_rate.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items()}, indent=1))
