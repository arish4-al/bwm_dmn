"""Stim / choice sensitivity of sequence and tornado cells that pass (or fail)
the pooled + cv detection test: prior-mech-analysis stage SP.
Parity: pass + fail real sums must equal stage RM sums over the group's clusters.

    /Users/ariliu/opt/anaconda3/envs/iblenv/bin/python seq_pass_sensitivity.py
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, '/Users/ariliu/int-brain-lab/prior-mech-analysis/scripts')
import fig45_sensitivity as fs
from fig45_plot_distances import distance_stats

RES = Path.home() / 'Downloads/ONE/alyx.internationalbrainlab.org/dmn/res'
SP = RES / 'sensitivity_standard_seqpass/stageSP'
RM = RES / 'sensitivity_standard_rm100/stageRM'
OUT = Path(__file__).parent / 'journals/figs/seq_tornado_sensitivity'
ANAL = ['S_stim', 'choice_stim', 'choice_move']
TYPES = {'seq_pass': ('sequence, pass', '#2f6db5'), 'seq_fail': ('sequence, fail', '#9bb7dc'),
         'tornado_pass': ('tornado, pass', '#e08a1e'), 'tornado_fail': ('tornado, fail', '#f0c58a')}

sp, _, nrand, n_done = fs.merged(SP)
rm = np.load(RM / 'population.npy', allow_pickle=True).item()
src = open(Path(__file__).parent / 'fig5.py').read()
ns = {}
exec(src[src.index('NEW_SEQ_CLUSTERS = ('):src.index('NEW_STINT_CLUSTERS')], ns)
clusters = {'seq': ns['NEW_SEQ_CLUSTERS'], 'tornado': list(range(22, 29))}

parity = {}
for g, cl in clusters.items():
    for a in ANAL:
        r = fs._rm_group(rm, a, cl)
        acc = {}
        for t in (f'{g}_pass', f'{g}_fail'):
            fs.add_to_acc(acc, {a: {'x': sp[a][t]}})
        q = acc[a]['x']
        parity[f'{g}|{a}'] = dict(
            n_equal=r['n'] == q['n'],
            max_rel_diff=float(max(np.abs(r['dist'][k] - q['dist'][k]).max() / np.abs(r['dist'][k]).max()
                                   for k in r['n'])))
print('parity', json.dumps(parity, indent=0))

res, tr = {}, {}
for t in TYPES:
    for a in ANAL:
        keys, md, sc = fs.population_traces(sp[a][t])
        st = distance_stats(md, sc)
        ex = md - sc.mean(0)
        res[f'{t}|{a}'] = dict(n=int(np.median([sp[a][t]['n'][k] for k in keys])), p=st['p_mean'],
                               excess=float(ex.mean()), peak=float(ex.max()))
        tr[(t, a)] = (fs.plot_ms(fs.ANALYSES[a]['win'], len(md)), md, sc)
for k, v in res.items():
    print(f'{k:26s} n/pair {v["n"]:6d} p {v["p"]:.4f} excess {v["excess"]:.4f} peak {v["peak"]:.4f}')

titles = {'S_stim': 'stim L vs R, stim-aligned 0-80 ms', 'choice_stim': 'choice L vs R, stim-aligned 0-150 ms',
          'choice_move': 'choice L vs R, move-aligned -150-0 ms'}
fig, axs = plt.subplots(4, 3, figsize=(11, 10), sharex='col')
for i, t in enumerate(TYPES):
    for j, a in enumerate(ANAL):
        ax = axs[i, j]
        x, md, sc = tr[(t, a)]
        lo, hi = np.percentile(sc, [2.5, 97.5], axis=0)
        ax.fill_between(x, lo, hi, color='0.8', lw=0, label='shuffle 2.5-97.5%')
        ax.plot(x, sc.mean(0), color='0.5', lw=0.8, label='shuffle mean')
        ax.plot(x, md, color=TYPES[t][1], lw=1.8, label='real')
        v = res[f'{t}|{a}']
        ax.text(0.02, 0.95, f'p {"≤.001" if v["p"] <= 0.001 else f"{v[chr(112)]:.3f}"}   n/pair {v["n"]}',
                transform=ax.transAxes, va='top', fontsize=8)
        if i == 0:
            ax.set_title(titles[a], fontsize=9)
        if j == 0:
            ax.set_ylabel(f'{TYPES[t][0]}\ndistance', fontsize=9)
        if i == 3:
            ax.set_xlabel('time (ms)')
        ax.spines[['top', 'right']].set_visible(False)
axs[0, 0].legend(fontsize=7, frameon=False, loc='lower right')
fig.tight_layout()
fig.savefig(OUT / 'seq_tornado_pass_fail_sensitivity.png', dpi=150)
json.dump(dict(insertions=n_done, nrand=nrand, parity=parity, results=res),
          open(OUT / 'seq_tornado_pass_fail_sensitivity.json', 'w'), indent=1)
print('wrote', OUT)
