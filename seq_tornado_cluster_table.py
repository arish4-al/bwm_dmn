"""Table figure of stage RM stim / choice sensitivity for all 100 Rastermap clusters.

Horizontal layout (clusters along x). Row 1: rm cluster id, coloured by group
(sparse = sequence clusters, dense = tornado 22-28, other; fig5.py colours).
Cluster 54 is shown as other, not sparse (user, 12-01).
Rows 2-3: stim (stim 0-80 ms), choice (stim-aligned 0-150 ms). A cell is shaded only if the cluster
passes that test (BH q <= 0.01 over the 100 clusters); the yellow shade is the peak excess,
max over window bins of (real distance - shuffle mean). Insignificant cells are white.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle, Patch

RM = Path.home() / 'Downloads/ONE/alyx.internationalbrainlab.org/dmn/res/sensitivity_standard_rm100/stageRM'
OUT = Path(__file__).parent / 'journals/figs/seq_tornado_sensitivity'
src = open(Path(__file__).parent / 'fig5.py').read()
ns = {}
exec(src[src.index('NEW_SEQ_CLUSTERS = ('):src.index('NEW_EXPECTED_COUNTS')], ns)
SEQ, TOR = set(ns['NEW_SEQ_CLUSTERS']) - {54}, set(ns['NEW_STINT_CLUSTERS'])
Q = 0.01
TESTS = [('S_stim', 'S_stim_q', 'stim'),
         ('choice_stim', 'choice_stim_q', 'choice')]
GROUP_COL = {'sparse': '#01789a', 'dense': '#e58324', 'other': '#d9d9d9'}  # fig5.SEQ_COL / STINT_COL

d = pd.read_csv(RM / 'select_rm/clusters.csv').set_index('cluster')
traces = np.load(RM / 'traces.npy', allow_pickle=True).item()
clusters = list(range(100))
group = {c: 'sparse' if c in SEQ else 'dense' if c in TOR else 'other' for c in clusters}

peak, q = {}, {}
for name, qcol, _ in TESTS:
    pk = []
    for c in clusters:
        r = traces[name][f'rm{c}']
        pk.append(float((r['md'].astype(float) - r['sc'].astype(float).mean(0)).max()))
    peak[name] = np.array(pk)
    q[name] = d.loc[clusters, qcol].to_numpy()

# one yellow scale shared by the two rows, so shades compare across tests
sig_peaks = np.concatenate([peak[n][q[n] <= Q] for n, _, _ in TESTS])
norm = Normalize(0, np.quantile(sig_peaks, 0.98))
cmap = matplotlib.colors.LinearSegmentedColormap.from_list('yel', ['#fff8cc', '#ffd60a', '#a68a00'])
LO, HI = 0.0, 1.0

# horizontal layout: clusters along x; rows = stim, choice, rm cluster (thinner, bottom)
H_CL, H_T = 0.6, 1.0
fig, ax = plt.subplots(figsize=(15, 1.5))
n = len(clusters)
for x, c in enumerate(clusters):
    y0 = 0.0
    ax.add_patch(Rectangle((x, y0), 1, H_CL, fc=GROUP_COL[group[c]], ec='w', lw=0.6))
    ax.text(x + 0.5, y0 + H_CL / 2, str(c), ha='center', va='center', fontsize=5.2,
            color='w' if group[c] != 'other' else 'k',
            weight='bold' if group[c] != 'other' else 'normal')
    for j, (name, _, _) in enumerate(TESTS):
        y = H_CL + (len(TESTS) - 1 - j) * H_T
        ok = q[name][c] <= Q
        fc = cmap(LO + (HI - LO) * norm(peak[name][c])) if ok else 'w'
        ax.add_patch(Rectangle((x, y), 1, H_T, fc=fc, ec='w' if ok else '#e6e6e6', lw=0.6))
ax.set_xlim(0, n)
ax.set_ylim(0, len(TESTS) * H_T + H_CL)
ax.set_yticks([H_CL / 2] + [H_CL + (len(TESTS) - 0.5 - j) * H_T for j in range(len(TESTS))],
              ['rm cluster'] + [t[2] for t in TESTS], fontsize=8)
ax.set_xticks([])
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)

fig.legend(handles=[Patch(fc=GROUP_COL[g], label=l) for g, l in
                    [('sparse', f'sparse ({len(SEQ)})'), ('dense', f'dense ({len(TOR)})'),
                     ('other', f'other ({100 - len(SEQ) - len(TOR)})')]],
           loc='upper left', bbox_to_anchor=(0.06, 0.12), ncol=3, fontsize=7, frameon=False)
cax = fig.add_axes([0.62, 0.02, 0.25, 0.05])
sm = plt.cm.ScalarMappable(norm=Normalize(norm.vmin, norm.vmax),
                           cmap=matplotlib.colors.ListedColormap(cmap(np.linspace(LO, HI, 256))))
cb = fig.colorbar(sm, cax=cax, orientation='horizontal')
cb.ax.tick_params(labelsize=6)
cax.text(-0.02, 0.5, 'peak excess distance\n(BH q ≤ 0.01; white = n.s.)', transform=cax.transAxes,
         ha='right', va='center', fontsize=6.5)
fig.subplots_adjust(left=0.06, right=0.995, top=0.98, bottom=0.3)
fig.savefig(OUT / 'seq_tornado_cluster_table.png', dpi=300, bbox_inches='tight', pad_inches=0.05)

json.dump({c: {'group': group[c], **{n: {'q': float(q[n][c]), 'peak_excess': peak[n][c]}
                                     for n, _, _ in TESTS}} for c in clusters},
          open(OUT / 'seq_tornado_cluster_table.json', 'w'), indent=1)
for n, _, _ in TESTS:
    s = q[n] <= Q
    print(f'{n}: {s.sum()} pass; peak excess of passing min {peak[n][s].min():.3f} '
          f'median {np.median(peak[n][s]):.3f} max {peak[n][s].max():.3f}; '
          f'top: {[clusters[i] for i in np.argsort(-peak[n] * s)[:5]]}')
print('colour max', norm.vmax)
