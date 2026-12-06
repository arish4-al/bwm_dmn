"""How many of the six trial types each unit passes, and which types co-occur,
for the all-trials criterion with odd/even peak agreement
(seq_detect_oddeven_stages.flags: pre-filter + p < .05 + odd/even peaks within
+-12.5 / +-6.25 ms), by Rastermap group.

  n types       number of the six types a unit passes (0-6)
  pair overlap  units passing both type i and type j
  obs / exp     pair overlap / (n_i * n_j / N), N = units in the group;
                1 = the two types pass independent sets
  draw-0 obs/exp same ratio for shuffle draw 0 tested as data at the peak-test
                stage (pre-filter + p0 < .05): the overlap expected from
                units that differ only in how easily they pass (rate, trials)
  combinations  exact sets of types passed, most common first

    /Users/ariliu/opt/anaconda3/envs/iblenv/bin/python seq_detect_oddeven_overlap.py
"""
import json
from collections import Counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import seq_detect_step2 as S2
import seq_detect_stages as ST
from seq_detect_oddeven_stages import flags

OUT = S2.OUT / 'oddeven_overlap'
TY = S2.SHORT


def ratio(M):
    M = M.astype(float)
    n, N = M.sum(0), len(M)
    obs = M.T @ M
    with np.errstate(invalid='ignore', divide='ignore'):
        return obs, obs / (np.outer(n, n) / N)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    z = dict(np.load(S2.DATA))
    raw = np.load(ST.STACK, allow_pickle=True).flat[0]
    pos = {u: i for i, u in enumerate(np.asarray(raw['uuids']).astype(str))}
    row = np.array([pos.get(u, -1) for u in z['uuid'].astype(str)])
    ins = row >= 0
    lab = np.full(len(row), -1)
    lab[ins] = raw['rm_labels'][row[ins]]
    cls = np.where(np.isin(lab, ST.SPARSE), 'sparse', np.where(np.isin(lab, ST.DENSE), 'dense', 'other'))
    cls[~ins] = ''
    F = flags(z)                                     # (units, 6, 4)
    N0 = ST.stages_all(z, 'p0')[:, :, 1]
    res = {}
    for g in ST.GROUPS:
        m = cls == g
        res[g] = dict(units=int(m.sum()))
        _, r0 = ratio(N0[m])
        res[g]['draw0_ratio'] = r0.tolist()
        for k, w in ((2, '12.5'), (3, '6.25')):
            M = F[m][:, :, k]
            obs, r = ratio(M)
            nt = M.sum(1)
            comb = Counter('+'.join(TY[i] for i in np.flatnonzero(x)) for x in M if x.any())
            res[g][w] = dict(n_types=np.bincount(nt, minlength=7).tolist(),
                             per_type=M.sum(0).tolist(), pair_obs=obs.astype(int).tolist(),
                             pair_ratio=r.tolist(), top=comb.most_common(15))
    json.dump(res, open(OUT / 'oddeven_overlap.json', 'w'), indent=1)

    # figure: n-types histogram (all groups), sparse pair matrices, sparse combinations
    fig = plt.figure(figsize=(17, 9.5))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.1])
    for c, w in enumerate(('12.5', '6.25')):
        ax = fig.add_subplot(gs[0, c])
        for j, g in enumerate(ST.GROUPS):
            h = np.array(res[g][w]['n_types'][1:]) / res[g]['units'] * 100
            ax.bar(np.arange(1, 7) + (j - 1) * 0.27, h, 0.27, color=ST.COL[g], label=g)
        ax.set_yscale('log')
        ax.set_xlabel('number of the six types passed')
        ax.set_ylabel('% of group')
        ax.set_title(f'peaks within ±{w} ms', fontsize=10)
        ax.legend(fontsize=8, frameon=False)
        ax.spines[['top', 'right']].set_visible(False)
    for c, (key, w, ttl) in enumerate((('pair_ratio', '12.5', 'sparse, ±12.5 ms: obs / exp'),
                                       ('draw0', None, 'sparse, draw 0 at p < .05: obs / exp'))):
        ax = fig.add_subplot(gs[0, 2 + c])
        R = np.array(res['sparse'][w][key] if w else res['sparse']['draw0_ratio'])
        O = np.array(res['sparse'][w]['pair_obs']) if w else None
        np.fill_diagonal(R, np.nan)
        im = ax.imshow(R, cmap='viridis', vmin=0, vmax=6)
        for i in range(6):
            for j in range(6):
                if i != j:
                    ax.text(j, i, f'{R[i, j]:.1f}' + (f'\n({O[i, j]})' if O is not None else ''),
                            ha='center', va='center', fontsize=7, color='w' if R[i, j] < 3.5 else 'k')
        ax.set_xticks(range(6), TY, fontsize=8)
        ax.set_yticks(range(6), TY, fontsize=8)
        ax.set_title(ttl, fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.8)
    for c, w in enumerate(('12.5', '6.25')):
        ax = fig.add_subplot(gs[1, 2 * c:2 * c + 2])
        top = res['sparse'][w]['top']
        ax.bar(range(len(top)), [t[1] for t in top], color=ST.COL['sparse'])
        ax.set_xticks(range(len(top)), [t[0] for t in top], rotation=60, ha='right', fontsize=8)
        ax.set_ylabel('sparse units')
        ax.set_title(f'sparse, ±{w} ms: exact sets of types passed (15 most common)', fontsize=10)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Pass = pre-filter + p < .05 on all trials + odd/even peaks within ±W, per trial type. '
                 'obs / exp = units passing both types / (n_i n_j / N); 1 = independent. '
                 'Brackets = units passing both.', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT / 'oddeven_overlap.png', dpi=100)
    for g in ST.GROUPS:
        print(g, res[g]['units'])
        for w in ('12.5', '6.25'):
            print(' ', w, res[g][w]['n_types'], res[g][w]['top'][:8])
        print('  r12.5', np.round(res[g]['12.5']['pair_ratio'], 1).tolist())
        print('  r6.25', np.round(res[g]['6.25']['pair_ratio'], 1).tolist())
        print('  r0   ', np.round(res[g]['draw0_ratio'], 1).tolist())
        print('  obs12.5', res[g]['12.5']['pair_obs'])


if __name__ == '__main__':
    main()
