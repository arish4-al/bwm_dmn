"""Pooled stim / choice sensitivity of the sequence and tornado cluster groups (stage RM)."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, '/Users/ariliu/int-brain-lab/prior-mech-analysis/scripts')
import fig45_sensitivity as fs
from fig45_plot_distances import distance_stats

RM = Path.home() / 'Downloads/ONE/alyx.internationalbrainlab.org/dmn/res/sensitivity_standard_rm100/stageRM'
OUT = Path('/Users/ariliu/int-brain-lab/bwm_dmn/journals/figs/seq_tornado_sensitivity')
OUT.mkdir(parents=True, exist_ok=True)

src = open('/Users/ariliu/int-brain-lab/bwm_dmn/fig5.py').read()
ns = {}
exec(src[src.index('NEW_SEQ_CLUSTERS = ('):src.index('NEW_STINT_CLUSTERS')], ns)
SEQ = sorted(ns['NEW_SEQ_CLUSTERS'])
GROUPS = {'sequence (26)': SEQ,
          'sequence without 5 (25)': [c for c in SEQ if c != 5],
          'tornado 22-28 (7)': list(range(22, 29))}
COLORS = {'sequence (26)': '#2f6db5', 'sequence without 5 (25)': '#8fb3e0',
          'tornado 22-28 (7)': '#e08a1e'}
ANAL = ['S_stim', 'choice_stim', 'choice_move']

pop = np.load(RM / 'population.npy', allow_pickle=True).item()


def calib(md, sc):
    """Leave-one-out: each shuffle draw tested as 'real' against the others."""
    ps = []
    for i in range(len(sc)):
        rest = np.delete(sc, i, 0)
        ps.append(distance_stats(sc[i], rest)['p_mean'])
    return float(np.mean(np.array(ps) < 0.05))


res, traces = {}, {}
for g, cl in GROUPS.items():
    for a in ANAL:
        r = fs._rm_group(pop, a, cl)
        keys, md, sc = fs.population_traces(r)
        st = distance_stats(md, sc)
        # per-cluster share of the pooled excess (dist summed over pairs, minus shuffle mean)
        contrib = {}
        for c in cl:
            rc = pop[a].get(f'rm{c}')
            if rc is None:
                continue
            e = sum((rc['dist'][k].sum() - rc['ctrl'][k].mean(0).sum()) / r['n'][k] for k in rc['n'])
            contrib[c] = e
        tot = sum(contrib.values())
        top = sorted(contrib.items(), key=lambda kv: -kv[1])[:3]
        res[(g, a)] = dict(n=int(np.median([r['n'][k] for k in keys])), p=st['p_mean'],
                           excess=float((md - sc.mean(0)).mean()),
                           peak=float((md - sc.mean(0)).max()),
                           top=[(c, round(v / tot, 2)) for c, v in top],
                           calib=calib(md, sc))
        traces[(g, a)] = (fs.plot_ms(fs.ANALYSES[a]['win'], len(md)), md, sc)

for (g, a), v in res.items():
    print(f'{g:26s} {a:12s} n/pair {v["n"]:6d}  p {v["p"]:.4f}  excess {v["excess"]:.4f}  '
          f'peak {v["peak"]:.4f}  top-share {v["top"]}  null-calib(p<.05) {v["calib"]:.3f}')

fig, axs = plt.subplots(len(GROUPS), 3, figsize=(11, 8), sharex='col')
titles = {'S_stim': 'stim L vs R, stim-aligned 0-80 ms', 'choice_stim': 'choice L vs R, stim-aligned 0-150 ms',
          'choice_move': 'choice L vs R, move-aligned -150-0 ms'}
for i, g in enumerate(GROUPS):
    for j, a in enumerate(ANAL):
        ax = axs[i, j]
        x, md, sc = traces[(g, a)]
        lo, hi = np.percentile(sc, [2.5, 97.5], axis=0)
        ax.fill_between(x, lo, hi, color='0.8', lw=0, label='shuffle 2.5-97.5%')
        ax.plot(x, sc.mean(0), color='0.5', lw=0.8, label='shuffle mean')
        ax.plot(x, md, color=COLORS[g], lw=1.8, label='real')
        v = res[(g, a)]
        p = '≤.001' if v['p'] <= 0.001 else f'{v["p"]:.3f}'
        ax.text(0.02, 0.95, f'p {p}', transform=ax.transAxes, va='top', fontsize=9)
        if i == 0:
            ax.set_title(titles[a], fontsize=9)
        if j == 0:
            ax.set_ylabel(f'{g}\ndistance', fontsize=9)
        if i == len(GROUPS) - 1:
            ax.set_xlabel('time (ms)')
        ax.spines[['top', 'right']].set_visible(False)
axs[0, 0].legend(fontsize=7, frameon=False, loc='center right')
fig.tight_layout()
fig.savefig(OUT / 'seq_tornado_pooled_sensitivity.png', dpi=150)
json.dump({f'{g}|{a}': v for (g, a), v in res.items()}, open(OUT / 'seq_tornado_pooled_sensitivity.json', 'w'),
          indent=1)
print('wrote', OUT)
