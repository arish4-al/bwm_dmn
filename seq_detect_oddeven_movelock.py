"""Movement-locked version of the +-6.25 ms test, and its overlap with the
stimulus-aligned test, per Rastermap group (sparse, dense, other).

Test (seq_detect_oddeven_stages.flags, index 3), the same on both runs:
pre-filter + p < .05 (peak test on all trials of the type) + odd and even
peaks within +-6.25 ms (non-wrapped columns, linear distance).
  stim run  seq_detect/seq_detect.npz        [0, 150) ms after stimulus
  move run  seq_detect_move/seq_detect.npz   [-150, 0) ms before first movement
            (seq_detect.py --align move, same units, types, trials and
            odd/even split; ORCD: ALIGN=move bash seq_detect/submit_seq_detect.sh)

Per group and type:
  stim n        units passing the stimulus-aligned test in that type
  also move     % of those also passing the movement-aligned test in that type
  move base     % of all the group's units passing the movement-aligned test in
                that type (overlap expected if the two tests were independent)
Union: passing in >= 1 type; 'also move' = passing the movement test in >= 1 type.

    /Users/ariliu/opt/anaconda3/envs/iblenv/bin/python seq_detect_oddeven_movelock.py
    ... --move-data PATH     (default: next to the stim run, seq_detect_move/)
"""
import argparse
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import seq_detect_step2 as S2
import seq_detect_stages as ST
from seq_detect_oddeven_stages import flags

OUT = S2.OUT / 'oddeven_movelock'
GR = ['sparse', 'dense', 'other']
MOVE_DATA = S2.DATA.parent.parent / 'seq_detect_move' / 'seq_detect.npz'


def main(move_path):
    OUT.mkdir(parents=True, exist_ok=True)
    zs, zm = dict(np.load(S2.DATA)), dict(np.load(move_path))
    if str(zm.get('align', 'stim')) != 'move':
        raise RuntimeError(f'{move_path}: align is not move')
    if not (zs['uuid'] == zm['uuid']).all() or list(zs['types']) != list(zm['types']):
        raise RuntimeError('stim and move runs differ in units or types')
    raw = np.load(ST.STACK, allow_pickle=True).flat[0]
    pos = {u: i for i, u in enumerate(np.asarray(raw['uuids']).astype(str))}
    row = np.array([pos.get(u, -1) for u in zs['uuid'].astype(str)])
    lab = np.full(len(row), -1)
    lab[row >= 0] = raw['rm_labels'][row[row >= 0]]
    inS, inD = np.isin(lab, ST.SPARSE), np.isin(lab, ST.DENSE)
    grp = {'sparse': inS & (row >= 0), 'dense': inD & (row >= 0), 'other': ~inS & ~inD & (row >= 0)}
    Fs, Fm = flags(zs)[:, :, 3], flags(zm)[:, :, 3]
    Fs = np.concatenate([Fs, Fs.any(1, keepdims=True)], 1)
    Fm = np.concatenate([Fm, Fm.any(1, keepdims=True)], 1)
    types = S2.SHORT + ['union']
    res = {}
    for g, m in grp.items():
        res[g] = {}
        for k, ty in enumerate(types):
            s = m & Fs[:, k]
            res[g][ty] = dict(n_group=int(m.sum()), n_stim=int(s.sum()), n_both=int((s & Fm[:, k]).sum()),
                              pct_also_move=float(100 * (s & Fm[:, k]).sum() / max(s.sum(), 1)),
                              pct_move_base=float(100 * (m & Fm[:, k]).sum() / m.sum()),
                              n_move=int((m & Fm[:, k]).sum()))
    json.dump(res, open(OUT / 'oddeven_movelock_w6.25.json', 'w'), indent=1)

    fig, ax = plt.subplots(figsize=(14, 5))
    x = np.arange(len(types))
    for j, g in enumerate(GR):
        xs = x + (j - 1) * 0.27
        v = [res[g][ty]['pct_also_move'] for ty in types]
        b = ax.bar(xs, v, 0.25, color=ST.COL[g], label=f'{g}: % of stim-passing also move-passing')
        ax.bar_label(b, [f"{res[g][ty]['pct_also_move']:.0f}%\n{res[g][ty]['n_both']}/{res[g][ty]['n_stim']}"
                         for ty in types], fontsize=7, padding=1)
        ax.scatter(xs, [res[g][ty]['pct_move_base'] for ty in types], marker='_', s=200, color='k', zorder=3,
                   label='% of all group units move-passing (independence)' if j == 0 else None)
    ax.set_xticks(x, types, fontsize=12)
    ax.set_ylabel('% of stimulus-passing units', fontsize=13)
    ax.set_ylim(0, 100)
    ax.legend(fontsize=9, frameon=False, loc='upper left')
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_title('Units passing the ±6.25 ms test aligned to stimulus ([0, 150) ms) that also pass it aligned to '
                 'first movement ([-150, 0) ms), same type (union: ≥ 1 type each)', fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / 'oddeven_movelock_w6.25.png', dpi=110)
    print('| group | ' + ' | '.join(types) + ' |')
    for g in GR:
        print(f'| {g} | ' + ' | '.join(f"{res[g][ty]['pct_also_move']:.0f}% ({res[g][ty]['n_both']:,}/"
                                       f"{res[g][ty]['n_stim']:,}; base {res[g][ty]['pct_move_base']:.0f}%)"
                                       for ty in types) + ' |')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--move-data', default=str(MOVE_DATA))
    main(ap.parse_args().move_data)
