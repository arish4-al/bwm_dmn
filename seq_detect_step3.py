"""Step 3 of journals/SEQ_DETECT.md: the sequence of detected units on
held-out trials, as Dorian 2025 Fig. S1 (odd/even validation).

Units: those passing the paper's criteria on odd trials (preferred type,
pre-filter, p < .05, reliability; seq_detect_step2.criteria 'odd'), or with
argument odd_tc the type-corrected version (preferred type = smallest p,
tested with p_corr; outputs step3_tc.*). Second argument cv: only units that
also pass on even trials (the even half is then partly selected, not held out). Each row
is the unit's preferred-type PETH (odd-trial choice), min-max scaled per row
and half; rows sorted by the odd-trial peak. Left: odd trials (the sort, a
diagonal by construction); right: even trials in the same order.

Groups: sequence, stim/integ, other (every unit that is neither; the
fr+region partners are a subset), all (the three together).

Peak reproducibility: odd vs even peak column on the preferred type; null =
each unit's odd peak paired with the even peak of another passing unit of
the same group (2,000 permutations), which keeps both peak distributions.

    /Users/ariliu/opt/anaconda3/envs/iblenv/bin/python seq_detect_step3.py
    ... seq_detect_step3.py odd [cv] pooled move   (movement-aligned pooled run;
        times in ms from first movement; outputs step3*_pooled_move.*)
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import seq_detect_step2 as S2
from seq_detect_step2 import COL, OUT, criteria, load

N_PERM = 2000
NEAR = 5          # columns (about 10 ms)
LATE = 62         # column starting at 129.5 ms: peaks centred in the last ~15 ms


def minmax(X):
    lo, hi = X.min(1, keepdims=True), X.max(1, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(hi > lo, (X - lo) / (hi - lo), 0)


def main(version='odd', units='passed'):
    z, groups, partners = load()
    O = criteria(z)[version]
    tag = ('' if version == 'odd' else '_tc') + ('' if units == 'passed' else '_cv') + S2.TAG
    # groups (convention from 2026-11-30): other = all passing units that are
    # neither sequence nor stim/integ (the fr+region partners are a subset of
    # it); all = the three classes together
    sets = {'sequence': groups['sequence'], 'stim/integ': groups['stim/integ'],
            'other': groups['other'],
            'all': np.concatenate([groups[g] for g in ('sequence', 'stim/integ', 'other')])}
    col = dict(COL, all='k')
    t0, xl = (-150, 'ms from first movement') if S2.TAG == '_pooled_move' else (0, 'ms after stimulus')
    t_ms = z['starts_ms'] + 6.25 + t0
    rng = np.random.default_rng(0)
    res = {}
    fig = plt.figure(figsize=(16, 11))
    gsp = fig.add_gridspec(3, 8, height_ratios=[1, 1, 0.8])
    for k, (g, idx) in enumerate(sets.items()):
        sel = np.unique(idx[O[units][idx]])        # partners: reused partners counted once
        pref = O['pref'][sel]
        A = z['P_circ'][0, sel, pref]              # odd, (units, 72)
        B = z['P_circ'][1, sel, pref]              # even
        po, pe = A.argmax(1), B.argmax(1)
        order = np.argsort(po, kind='stable')
        d = np.abs(po - pe)
        null_med, null_near = [], []
        for _ in range(N_PERM):
            dn = np.abs(po - pe[rng.permutation(len(pe))])
            null_med.append(np.median(dn)), null_near.append((dn <= NEAR).mean())
        null_med, null_near = np.array(null_med), np.array(null_near)
        res[g] = dict(
            n=int(len(sel)), r_peak=float(np.corrcoef(po, pe)[0, 1]),
            median_dpeak=float(np.median(d)), median_dpeak_null=float(np.mean(null_med)),
            p_median=float((1 + (null_med <= np.median(d)).sum()) / (N_PERM + 1)),
            frac_near=float((d <= NEAR).mean()), frac_near_null=float(null_near.mean()),
            p_near=float((1 + (null_near >= (d <= NEAR).mean()).sum()) / (N_PERM + 1)),
            frac_peak_last20ms=float((po >= LATE).mean()))
        e = po < LATE                               # odd peak before the last ~20 ms
        dn_e = [np.abs(po[e] - pe[e][rng.permutation(e.sum())]) for _ in range(N_PERM)]
        near_e = np.array([(x <= NEAR).mean() for x in dn_e])
        res[g].update(n_early=int(e.sum()), r_peak_early=float(np.corrcoef(po[e], pe[e])[0, 1]),
                      frac_near_early=float((d[e] <= NEAR).mean()),
                      frac_near_early_null=float(near_e.mean()),
                      p_near_early=float((1 + (near_e >= (d[e] <= NEAR).mean()).sum()) / (N_PERM + 1)))
        r = gsp[0 if k < 2 else 1, (k % 2) * 4:(k % 2) * 4 + 4].subgridspec(1, 2, wspace=0.05)
        for j, (X, lab) in enumerate([(A, 'odd (sorted)'), (B, 'even (held out)' if units == 'passed' else 'even (also selected on)')]):
            ax = fig.add_subplot(r[j])
            ax.imshow(minmax(X[order]), aspect='auto', cmap='gray_r', interpolation='none',
                      extent=[t0, t0 + 150, len(sel), 0])
            ax.set_title(f'{g}, n = {len(sel)}: {lab}', fontsize=9, color=col[g])
            ax.set_xlabel(xl, fontsize=8)
            if j:
                ax.set_yticks([])
            else:
                ax.set_ylabel('units, sorted by odd peak', fontsize=8)
        ax = fig.add_subplot(gsp[2, 2 * k:2 * k + 2])
        ax.scatter(t_ms[po] + rng.uniform(-1, 1, len(po)), t_ms[pe] + rng.uniform(-1, 1, len(pe)),
                   s=3 if len(po) > 300 else 8, alpha=0.4, color=col[g], lw=0)
        ax.plot([t0, t0 + 150], [t0, t0 + 150], 'k', lw=0.5)
        ax.set_aspect('equal')
        ax.set_xlabel('odd peak (ms)', fontsize=8)
        ax.set_ylabel('even peak (ms)', fontsize=8)
        ax.set_title(f"r = {res[g]['r_peak']:.2f}; |Δ| ≤ 10 ms: {100 * res[g]['frac_near']:.0f}% "
                     f"(null {100 * res[g]['frac_near_null']:.0f}%)", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / f'step3{tag}.png', dpi=130)
    json.dump(res, open(OUT / f'step3{tag}.json', 'w'), indent=1)
    for g, r in res.items():
        print(g, {k: round(v, 4) for k, v in r.items()})
    print('->', OUT / f'step3{tag}.png')


if __name__ == '__main__':
    import sys
    if 'pooled' in sys.argv[1:]:
        c = [a for a in sys.argv[1:] if a in S2.CONTRASTS]
        S2.use_pooled(c[0] if c else None, 'move' if 'move' in sys.argv[1:] else 'stim')
        sys.argv = [a for a in sys.argv if a not in ('pooled', 'move') + S2.CONTRASTS]
    main(sys.argv[1] if len(sys.argv) > 1 else 'odd',     # 'odd' or 'odd_tc'
         sys.argv[2] if len(sys.argv) > 2 else 'passed')  # 'passed' or 'cv'
