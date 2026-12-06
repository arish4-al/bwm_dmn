"""Per Rastermap cluster: % of the cluster's units that pass the +-6.25 ms test
(pre-filter + p < .05 + odd/even peaks within +-6.25 ms, all trials,
seq_detect_oddeven_stages.flags) in >= 1 of the six trial types.
Denominator: the cluster's units present in the seq_detect run.
Bars coloured by group: sparse (sequence clusters), dense (22-28), other.

    /Users/ariliu/opt/anaconda3/envs/iblenv/bin/python seq_detect_oddeven_clusters.py
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

import seq_detect_step2 as S2
import seq_detect_stages as ST
from seq_detect_oddeven_stages import flags

OUT = S2.OUT / 'oddeven_overlap'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    z = dict(np.load(S2.DATA))
    raw = np.load(ST.STACK, allow_pickle=True).flat[0]
    pos = {u: i for i, u in enumerate(np.asarray(raw['uuids']).astype(str))}
    row = np.array([pos.get(u, -1) for u in z['uuid'].astype(str)])
    ok = row >= 0
    lab = np.asarray(raw['rm_labels'])[row[ok]]
    P = flags(z)[ok][:, :, 3].any(1)
    cl = np.arange(lab.max() + 1)
    n = np.bincount(lab, minlength=len(cl))
    k = np.bincount(lab, weights=P, minlength=len(cl))
    with np.errstate(invalid='ignore'):
        pct = 100 * k / n
    grp = np.where(np.isin(cl, ST.SPARSE), 'sparse', np.where(np.isin(cl, ST.DENSE), 'dense', 'other'))
    fig, ax = plt.subplots(figsize=(18, 5))
    ax.bar(cl, pct, 0.85, color=[ST.COL[g] for g in grp])
    hs = []
    for g in ('sparse', 'dense', 'other'):
        m = grp == g
        hs.append(Patch(color=ST.COL[g], label=f'{g}: {int(k[m].sum()):,} / {int(n[m].sum()):,} units pass ({100 * k[m].sum() / n[m].sum():.1f}%)'))
    ax.set_xticks(cl[::2])
    ax.set_xticks(cl, minor=True)
    ax.tick_params(axis='x', labelsize=10)
    ax.tick_params(axis='y', labelsize=11)
    ax.set_xlim(-0.8, cl[-1] + 0.8)
    ax.set_xlabel('Rastermap cluster', fontsize=14)
    ax.set_ylabel('% of cluster’s units passing', fontsize=14)
    ax.legend(handles=hs, fontsize=11, frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title('Units passing pre-filter + p < .05 with odd/even peaks within ±6.25 ms in ≥ 1 of the six trial '
                 'types, as % of each Rastermap cluster', fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / 'oddeven_clusters_w6.25.png', dpi=110)
    json.dump(dict(cluster=cl.tolist(), group=grp.tolist(), n=n.tolist(), n_pass=k.astype(int).tolist(),
                   pct=[None if np.isnan(v) else float(v) for v in pct]),
              open(OUT / 'oddeven_clusters_w6.25.json', 'w'), indent=1)
    for g in ('sparse', 'dense', 'other'):
        m = grp == g
        print(g, 'clusters', m.sum(), 'pct range', np.nanmin(pct[m]).round(1), np.nanmax(pct[m]).round(1),
              'median', np.nanmedian(pct[m]).round(1))
    print('min n', n.min())


if __name__ == '__main__':
    main()
