"""The 15 most common exact sets of trial types passed by sparse units, as % of
the sparse union (units passing in >= 1 of the six types), with the same sets
for dense units as % of the dense union. Pass = pre-filter + p < .05 +
odd/even peaks within +-W ms on all trials (seq_detect_oddeven_stages.flags).
Exact set: the unit passes exactly these types and no other.

Second figure (oddeven_ntypes.png): % of each group's union passing in
exactly 1, 2, ..., 6 of the six types, sparse vs dense.

Third figure (oddeven_pairs.png): for each pair of types, units passing both
(whatever else they pass), as % of the group's union, sparse vs dense; pairs
ordered by the sparse count at +-12.5 ms.

    /Users/ariliu/opt/anaconda3/envs/iblenv/bin/python seq_detect_oddeven_topsets.py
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
GR = ['sparse', 'dense']


def main():
    z = dict(np.load(S2.DATA))
    raw = np.load(ST.STACK, allow_pickle=True).flat[0]
    pos = {u: i for i, u in enumerate(np.asarray(raw['uuids']).astype(str))}
    row = np.array([pos.get(u, -1) for u in z['uuid'].astype(str)])
    lab = np.full(len(row), -1)
    lab[row >= 0] = raw['rm_labels'][row[row >= 0]]
    cls = np.where(np.isin(lab, ST.SPARSE), 'sparse', np.where(np.isin(lab, ST.DENSE), 'dense', 'other'))
    cls[row < 0] = ''
    F = flags(z)
    fig, axs = plt.subplots(2, 1, figsize=(16, 9.5))
    res = {}
    for ax, (k, W) in zip(axs, ((2, '12.5'), (3, '6.25'))):
        cnt, nu = {}, {}
        for g in GR:
            M = F[cls == g][:, :, k]
            M = M[M.any(1)]
            nu[g] = len(M)
            cnt[g] = Counter('+'.join(TY[i] for i in np.flatnonzero(x)) for x in M)
        sets = [s for s, _ in cnt['sparse'].most_common(15)]
        res[W] = dict(union=nu, sets=sets,
                      n={g: [cnt[g][s] for s in sets] for g in GR},
                      pct={g: [100 * cnt[g][s] / nu[g] for s in sets] for g in GR})
        x = np.arange(len(sets))
        for j, g in enumerate(GR):
            pc = res[W]['pct'][g]
            b = ax.bar(x + (j - 0.5) * 0.4, pc, 0.4, color=ST.COL[g],
                       label=f'{g} (union = {nu[g]:,} units)')
            ax.bar_label(b, [f'{v:.1f}' for v in pc], fontsize=7, padding=1)
        ax.set_xticks(x, sets, rotation=35, ha='right', fontsize=9)
        ax.set_ylabel('% of the group’s union')
        ax.set_title(f'odd/even peaks within ±{W} ms', fontsize=11)
        ax.legend(fontsize=9, frameon=False)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_ylim(0, max(max(res[W]['pct'][g]) for g in GR) * 1.12)
    fig.suptitle('The 15 most common exact sets of trial types passed by sparse units (passes exactly these '
                 'types, no other), as % of units passing in ≥ 1 type;\n'
                 'dense units on the same sets, as % of the dense union. Pass = pre-filter + p < .05 + '
                 'odd/even peak agreement, all trials.', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / 'oddeven_topsets.png', dpi=110)
    json.dump(res, open(OUT / 'oddeven_topsets.json', 'w'), indent=1)

    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    nt = {}
    for ax, (k, W) in zip(axs, ((2, '12.5'), (3, '6.25'))):
        nt[W] = {}
        for j, g in enumerate(GR):
            M = F[cls == g][:, :, k]
            M = M[M.any(1)]
            h = np.bincount(M.sum(1), minlength=7)[1:]
            pc = 100 * h / len(M)
            nt[W][g] = dict(union=len(M), n=h.tolist(), pct=pc.tolist())
            b = ax.bar(np.arange(1, 7) + (j - 0.5) * 0.4, pc, 0.4, color=ST.COL[g],
                       label=f'{g} (union = {len(M):,} units)')
            ax.bar_label(b, [f'{v:.1f}' for v in pc], fontsize=8, padding=1)
        ax.set_xticks(range(1, 7))
        ax.set_xlabel('number of the six types passed')
        ax.set_title(f'odd/even peaks within ±{W} ms', fontsize=11)
        ax.legend(fontsize=9, frameon=False)
        ax.spines[['top', 'right']].set_visible(False)
    axs[0].set_ylabel('% of the group’s union')
    fig.suptitle('Units passing in exactly k of the six trial types, as % of units passing in ≥ 1 type. '
                 'Pass = pre-filter + p < .05 + odd/even peak agreement, all trials.', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / 'oddeven_ntypes.png', dpi=110)
    json.dump(nt, open(OUT / 'oddeven_ntypes.json', 'w'), indent=1)
    print(json.dumps(nt))

    pairs = [(i, j) for i in range(6) for j in range(i + 1, 6)]
    pr = {}
    for k, W in ((2, '12.5'), (3, '6.25')):
        pr[W] = {}
        for g in GR:
            M = F[cls == g][:, :, k]
            nu = int(M.any(1).sum())
            n = [int((M[:, i] & M[:, j]).sum()) for i, j in pairs]
            pr[W][g] = dict(union=nu, n=n, pct=[100 * v / nu for v in n])
    order = np.argsort(-np.array(pr['12.5']['sparse']['n']), kind='stable')
    names = [f'{TY[pairs[o][0]]} + {TY[pairs[o][1]]}' for o in order]
    fig, axs = plt.subplots(2, 1, figsize=(15, 8.5), sharey=True)
    for ax, W in zip(axs, ('12.5', '6.25')):
        x = np.arange(len(order))
        for j, g in enumerate(GR):
            pc = np.array(pr[W][g]['pct'])[order]
            b = ax.bar(x + (j - 0.5) * 0.4, pc, 0.4, color=ST.COL[g],
                       label=f"{g} (union = {pr[W][g]['union']:,} units)")
            ax.bar_label(b, [f'{v:.1f}' for v in pc], fontsize=7, padding=1)
        ax.set_xticks(x, names, rotation=30, ha='right', fontsize=9)
        ax.set_ylabel('% of the group’s union')
        ax.set_title(f'odd/even peaks within ±{W} ms', fontsize=11)
        ax.legend(fontsize=9, frameon=False)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Units passing both types of each pair (whatever else they pass), as % of units passing in '
                 '≥ 1 type. Pass = pre-filter + p < .05 + odd/even peak agreement, all trials.', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / 'oddeven_pairs.png', dpi=110)
    pr['pairs'] = [f'{TY[i]} + {TY[j]}' for i, j in pairs]
    json.dump(pr, open(OUT / 'oddeven_pairs.json', 'w'), indent=1)
    for o in order:
        print('| ' + pr['pairs'][o] + ' | ' + ' | '.join(
            f"{pr[W][g]['n'][o]:,} ({pr[W][g]['pct'][o]:.1f}%)" for W in ('12.5', '6.25') for g in GR) + ' |')
    for W in res:
        print(W, res[W]['union'])
        for i, s in enumerate(res[W]['sets']):
            print(f"  {s:12s}", [f"{res[W]['n'][g][i]} ({res[W]['pct'][g][i]:.1f}%)" for g in GR])


if __name__ == '__main__':
    main()
