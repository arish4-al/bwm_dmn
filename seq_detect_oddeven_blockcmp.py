"""Peak-time alignment between trial-type unions, per Rastermap group.

Units: units of the group passing pre-filter + p < .05 + odd/even peaks within
+-6.25 ms (seq_detect_oddeven_stages.flags, no wrap). Each column uses the
units passing in >= 1 type of its own (sorting) union; chg and mis ignored.

Unions (all trials, no odd/even split; trial-weighted mean of the odd and even
P_circ halves of each type, on the 67 non-wrapped columns inside [0, 150) ms):
  block L      LLL + RLR   (stimLbLcL, stimRbLcR)
  block R      LRL + RRR   (stimLbRcL, stimRbRcR)
  concordant   LLL + RRR   (stimulus side = block side)
  discordant   LRL + RLR
Columns: (1) block L passers, block L (sorted) vs block R; (2) block R
passers, block R (sorted) vs block L; (3) concordant passers, concordant
(sorted) vs discordant; (4) discordant passers, discordant (sorted) vs
concordant. Row 3: peak time of the sorting union vs the other union, Pearson
r over units. Peak = argmax column (centre = start + 6.25 ms).

Selection used each type's own trials, so neither union is held out.

    /Users/ariliu/opt/anaconda3/envs/iblenv/bin/python seq_detect_oddeven_blockcmp.py
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import seq_detect_step2 as S2
import seq_detect_stages as ST
from seq_detect_oddeven_stages import flags
from seq_detect_step3 import minmax

OUT = S2.OUT / 'oddeven_blockcmp'
TI = {t: i for i, t in enumerate(S2.SHORT)}
UN = {'block L': ['LLL', 'RLR'], 'block R': ['LRL', 'RRR'],
      'concordant': ['LLL', 'RRR'], 'discordant': ['LRL', 'RLR']}
CMP = [('block L', 'block R'), ('block R', 'block L'),
       ('concordant', 'discordant'), ('discordant', 'concordant')]


def union_curve(z, types, nw):
    idx = [TI[t] for t in types]
    n = z['ntr'][:, idx, 1:].astype(float)                    # (units, k, 2): odd, even
    P = z['P_circ'][:, :, idx][..., nw].astype(float)         # (2, units, k, 67)
    num = (P[0] * n[:, :, 0, None] + P[1] * n[:, :, 1, None]).sum(1)
    with np.errstate(invalid='ignore'):
        return num / n.sum((1, 2))[:, None]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    z = dict(np.load(S2.DATA))
    raw = np.load(ST.STACK, allow_pickle=True).flat[0]
    pos = {u: i for i, u in enumerate(np.asarray(raw['uuids']).astype(str))}
    row = np.array([pos.get(u, -1) for u in z['uuid'].astype(str)])
    lab = np.full(len(row), -1)
    lab[row >= 0] = raw['rm_labels'][row[row >= 0]]
    inS, inD = np.isin(lab, ST.SPARSE), np.isin(lab, ST.DENSE)
    grp = {'sparse': inS, 'dense': inD, 'other': ~inS & ~inD}
    nw = np.flatnonzero(z['starts_ms'] + 12.5 <= 150 + 1e-9)
    t = z['starts_ms'][nw] + 6.25
    F = flags(z)[:, :, 3]                                     # +-6.25 ms
    passing = {nm: F[:, [TI[x] for x in ty]].any(1) for nm, ty in UN.items()}
    curves = {nm: union_curve(z, ty, nw) for nm, ty in UN.items()}
    rng = np.random.default_rng(0)
    res = {}
    for g, m in grp.items():
        fig, axs = plt.subplots(3, 4, figsize=(19, 13), gridspec_kw=dict(height_ratios=[1.3, 1.3, 1]))
        res[g] = {}
        for c, (a, b) in enumerate(CMP):
            sel = np.flatnonzero((row >= 0) & m & passing[a])
            A, B = curves[a][sel], curves[b][sel]
            pa, pb = t[A.argmax(1)], t[B.argmax(1)]
            order = np.argsort(pa, kind='stable')
            r = float(np.corrcoef(pa, pb)[0, 1])
            d = np.abs(pa - pb)
            res[g][f'{a} vs {b}'] = dict(n=int(len(sel)), r_peak=r, pct_within_6_25=float(100 * (d <= 6.25).mean()),
                                         pct_within_12_5=float(100 * (d <= 12.5).mean()),
                                         median_abs_diff_ms=float(np.median(d)))
            for h, (nm, X) in enumerate(((a, A), (b, B))):
                ax = axs[h, c]
                ax.imshow(minmax(X[order]), aspect='auto', cmap='gray_r', interpolation='none',
                          extent=[0, 150, len(sel), 0])
                ax.set_title((f'{a} passers, n = {len(sel):,}\n{nm} (sorted)' if h == 0
                              else f'{nm} ({a} order)'), fontsize=11)
                ax.set_xticks([0, 50, 100, 150])
                ax.set_xlabel('ms after stimulus', fontsize=9)
                if c == 0:
                    ax.set_ylabel('units', fontsize=10)
            ax = axs[2, c]
            ax.scatter(pa + rng.uniform(-1, 1, len(pa)), pb + rng.uniform(-1, 1, len(pb)),
                       s=3, alpha=0.3, color=ST.COL[g], lw=0)
            ax.plot([0, 150], [0, 150], 'k', lw=0.5)
            ax.set_aspect('equal')
            ax.set_xlim(0, 150), ax.set_ylim(0, 150)
            ax.set_xlabel(f'{a} peak (ms)', fontsize=10)
            ax.set_ylabel(f'{b} peak (ms)', fontsize=10)
            ax.set_title(f'r = {r:.2f}', fontsize=11)
        fig.suptitle(f'{g.capitalize()} units passing the ±6.25 ms test in ≥ 1 type of the sorting union '
                     f'(block L = LLL + RLR, block R = LRL + RRR, concordant = LLL + RRR, discordant = LRL + RLR).'
                     f'\nAll-trial PETH of each union; rows min-max scaled. The second union is not used in '
                     f'selection, but may share units passing there too.', fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(OUT / f'oddeven_blockcmp_{g}_w6.25.png', dpi=110)
        plt.close(fig)
        print(g, res[g])
    json.dump(res, open(OUT / 'oddeven_blockcmp_w6.25.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
