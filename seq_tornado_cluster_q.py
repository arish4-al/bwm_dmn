"""Per-cluster stim / choice sensitivity (stage RM, BH q over 100 clusters) for the sequence and tornado clusters."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEL = Path.home() / 'Downloads/ONE/alyx.internationalbrainlab.org/dmn/res/sensitivity_standard_rm100/stageRM/select_rm'
OUT = Path(__file__).parent / 'journals/figs/seq_tornado_sensitivity'
src = open(Path(__file__).parent / 'fig5.py').read()
ns = {}
exec(src[src.index('NEW_SEQ_CLUSTERS = ('):src.index('NEW_EXPECTED_COUNTS')], ns)
SEQ, TOR = sorted(ns['NEW_SEQ_CLUSTERS']), ns['NEW_STINT_CLUSTERS']
TESTS = ['S_stim_q', 'choice_stim_q', 'choice_move_q']

d = pd.read_csv(SEL / 'clusters.csv').set_index('cluster')
cl = SEQ + TOR
q = d.loc[cl, TESTS].to_numpy()

fig, ax = plt.subplots(figsize=(12, 2.6))
im = ax.imshow(-np.log10(q.T), aspect='auto', cmap='viridis', vmin=0, vmax=3.1)
for i, c in enumerate(cl):
    for j, t in enumerate(TESTS):
        if q[i, j] <= 0.01:
            ax.text(i, j, '*', ha='center', va='center', color='w', fontsize=12)
ax.axvline(len(SEQ) - 0.5, color='w', lw=2)
ax.set_xticks(range(len(cl)), cl, fontsize=7)
ax.set_yticks(range(3), ['stim L vs R\n(stim 0-80 ms)', 'choice L vs R\n(stim 0-150 ms)', 'choice L vs R\n(move -150-0 ms)'],
              fontsize=8)
ax.set_xlabel(f'rastermap cluster (sequence: {len(SEQ)} | tornado: {len(TOR)})')
fig.colorbar(im, ax=ax, label='-log10 BH q', pad=0.01)
ax.set_title('* = BH q ≤ 0.01 (over 100 clusters, per test)', fontsize=9)
fig.tight_layout()
fig.savefig(OUT / 'seq_tornado_cluster_q.png', dpi=150)
json.dump({int(c): dict(zip(TESTS, map(float, q[i]))) for i, c in enumerate(cl)},
          open(OUT / 'seq_tornado_cluster_q.json', 'w'), indent=1)
print('wrote', OUT)
