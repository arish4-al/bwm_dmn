"""Step-3 layout (seq_detect_step3.py) for sparse units, one column per trial
type: units passing the all-trials criterion with odd/even peak agreement in
that type (seq_detect_oddeven_stages.flags: pre-filter + p < .05 + odd and
even peaks within +-W ms). A unit passing several types appears in each.

Rows: (1) odd-trial PETH of that type (the 67 columns inside [0, 150) ms), min-max scaled per row,
sorted by the odd peak; (2) even-trial PETH in the same order and scaling
convention; (3) odd vs even peak with Pearson r. Peaks: non-wrapped columns
only (oe_peaks). The even half is not held
out: peak agreement within +-W is part of the selection.

    /Users/ariliu/opt/anaconda3/envs/iblenv/bin/python seq_detect_oddeven_step3.py 12.5
    ... seq_detect_oddeven_step3.py 6.25 dense    (group: sparse (default), dense or other)
    ... seq_detect_oddeven_step3.py 6.25 dense move

move: the same units (selected on stimulus-aligned trials) in the same row
order (stimulus-aligned odd peak), shown with their movement-aligned PETHs
from the Rastermap stack (fig5.CONDITIONS_M: block_change_m, sLbLchoiceL,
sLbRchoiceL, sRbRchoiceR, sRbLchoiceR, mistake_m; [-150, 0) ms before first
movement; odd = concat_z_train, even = concat_z, z-scored; first 67 columns,
i.e. boxcars ending by 0 ms). Row 3: movement-aligned odd vs even peak (argmax
over those columns) with Pearson r; both movement halves are unselected.
The stack's movement copies keep trials < 3 into a block, the stimulus
copies drop them, so the trial sets are close but not identical.
"""
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import seq_detect_step2 as S2
import seq_detect_stages as ST
from seq_detect_oddeven_stages import flags, oe_peaks
from seq_detect_step3 import minmax

OUT = S2.OUT / 'oddeven_step3'


MOVE = ['block_change_m', 'sLbLchoiceL', 'sLbRchoiceL', 'sRbRchoiceR', 'sRbLchoiceR', 'mistake_m']


def main(W, g='sparse', align='stim'):
    OUT.mkdir(parents=True, exist_ok=True)
    k = {12.5: 2, 6.25: 3}[W]
    z = dict(np.load(S2.DATA))
    raw = np.load(ST.STACK, allow_pickle=True).flat[0]
    pos = {u: i for i, u in enumerate(np.asarray(raw['uuids']).astype(str))}
    row = np.array([pos.get(u, -1) for u in z['uuid'].astype(str)])
    lab = np.full(len(row), -1)
    lab[row >= 0] = raw['rm_labels'][row[row >= 0]]
    inS, inD = np.isin(lab, ST.SPARSE), np.isin(lab, ST.DENSE)
    sparse = (row >= 0) & {'sparse': inS, 'dense': inD, 'other': ~inS & ~inD}[g]   # units of group g
    P = flags(z)[:, :, k] & sparse[:, None]
    OE = oe_peaks(z)                                        # (2, units, 6), no wrap
    nw = np.flatnonzero(z['starts_ms'] + 12.5 <= 150 + 1e-9)  # columns inside [0, 150) ms
    t_ms = z['starts_ms'] + 6.25
    if align == 'move':                                     # stack rows, movement-aligned segments
        off = np.cumsum([0] + [raw['len'][k] for k in raw['ttypes']])
        seg = {k: off[i] for i, k in enumerate(raw['ttypes'])}
        cols = np.stack([seg[k] + nw for k in MOVE])         # (6, 67)
        MV = [np.asarray(raw[key], float) for key in ('concat_z_train', 'concat_z')]
    rng = np.random.default_rng(0)
    c = ST.COL[g]
    res = {}
    fig, axs = plt.subplots(3, 6, figsize=(20, 10.5), gridspec_kw=dict(height_ratios=[1.3, 1.3, 1]))
    for ti, ty in enumerate(S2.SHORT):
        sel = np.flatnonzero(P[:, ti])
        po, pe = OE[0, sel, ti], OE[1, sel, ti]
        order = np.argsort(po, kind='stable')
        if align == 'move':
            img = [MV[h][row[sel]][:, cols[ti]] for h in (0, 1)]
            qo, qe = nw[img[0].argmax(1)], nw[img[1].argmax(1)]
            r = float(np.corrcoef(t_ms[qo], t_ms[qe])[0, 1])
            sx, sy, x0 = t_ms[qo] - 150, t_ms[qe] - 150, -150
        else:
            img = [z['P_circ'][h, sel, ti][:, nw] for h in (0, 1)]
            r = float(np.corrcoef(t_ms[po], t_ms[pe])[0, 1])
            sx, sy, x0 = t_ms[po], t_ms[pe], 0
        res[ty] = dict(n=int(len(sel)), r_peak=r)
        for h, nm in ((0, 'odd trials (stim order)' if align == 'move' else 'odd trials (sorted)'),
                      (1, 'even trials')):
            ax = axs[h, ti]
            ax.imshow(minmax(img[h][order]), aspect='auto', cmap='gray_r',
                      interpolation='none', extent=[x0, x0 + 150, len(sel), 0])
            ax.set_title(f'{ty}, n = {len(sel)}\n{nm}' if h == 0 else nm, fontsize=15)
            ax.set_xticks(x0 + np.array([0, 50, 100, 150]))
            ax.set_xlabel('ms from first movement' if align == 'move' else 'ms after stimulus', fontsize=13)
            if ti == 0:
                ax.set_ylabel('units, sorted by\nstim-aligned odd peak' if align == 'move'
                              else 'units, sorted by odd peak', fontsize=14)
        ax = axs[2, ti]
        ax.scatter(sx + rng.uniform(-1, 1, len(po)), sy + rng.uniform(-1, 1, len(pe)),
                   s=4, alpha=0.4, color=c, lw=0)
        ax.plot([x0, x0 + 150], [x0, x0 + 150], 'k', lw=0.5)
        ax.set_aspect('equal')
        ax.set_xlim(x0, x0 + 150), ax.set_ylim(x0, x0 + 150)
        ax.set_xlabel(('move-aligned ' if align == 'move' else '') + 'odd peak (ms)', fontsize=14)
        if ti == 0:
            ax.set_ylabel(('move-aligned\n' if align == 'move' else '') + 'even peak (ms)', fontsize=14)
        ax.set_title(f'r = {r:.2f}', fontsize=15)
    if align == 'move':
        fig.suptitle(f'{g.capitalize()} units passing pre-filter + p < .05 (all trials, stimulus-aligned) with odd and '
                     f'even peaks within ±{W:g} ms, shown aligned to first movement ([-150, 0) ms, Rastermap stack), '
                     f'per trial type.\nSame units and row order as the stimulus-aligned plot. Rows min-max scaled '
                     f'per half. Both movement-aligned halves are unselected.', fontsize=12)
    else:
        fig.suptitle(f'{g.capitalize()} units passing pre-filter + p < .05 (all trials) with odd and even peaks within ±{W:g} ms, '
                     f'per trial type. Rows min-max scaled per half.\nEven trials are not held out: peak agreement '
                     f'is part of the selection.',
                     fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / f'oddeven_step3_{g}_w{W:g}{"_move" if align == "move" else ""}.png', dpi=120)
    json.dump(res, open(OUT / f'oddeven_step3_{g}_w{W:g}{"_move" if align == "move" else ""}.json', 'w'), indent=1)
    print(W, res)


if __name__ == '__main__':
    main(float(sys.argv[1]), *sys.argv[2:4])
