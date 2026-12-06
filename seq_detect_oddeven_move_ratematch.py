"""Rate-matched comparison of movement-aligned odd/even peak agreement, sparse
vs dense units passing the +-6.25 ms test (stimulus-aligned, per type), as in
oddeven_step3_{sparse,dense}_w6.25_move.png.

Per type: units passing in that type. Movement-aligned odd / even PETH:
stack concat_z_train / concat_z, segment fig5.CONDITIONS_M of the type,
[-150, 0) ms before first movement, first 67 columns; peak = argmax.
r = Pearson r over units of odd vs even movement-aligned peak (both halves
unselected).
Rate: stack 'fr' x 80 (Hz), Figure 5's rate. Matching: units binned by
log10 rate (0.1 wide); in each bin the same number of sparse and dense units
is drawn at random (the smaller count). 200 matching draws; r per group per
draw. p (draw 0): sparse and dense labels shuffled within rate bins on the
matched set, 2,000 shuffles, two-sided on r_dense - r_sparse.
Calibration: 200 shuffles tested as data against the other shuffles.

    /Users/ariliu/opt/anaconda3/envs/iblenv/bin/python seq_detect_oddeven_move_ratematch.py
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import seq_detect_step2 as S2
import seq_detect_stages as ST
from seq_detect_oddeven_stages import flags
from seq_detect_oddeven_step3 import MOVE

OUT = S2.OUT / 'oddeven_step3'
GR = ['sparse', 'dense']
N_DRAW, N_SHUF, SEED = 200, 2000, 0
BW = 0.1


def match(bs, bd, rng):
    S, D = [], []
    for b in np.intersect1d(bs, bd):
        i_s, i_d = np.flatnonzero(bs == b), np.flatnonzero(bd == b)
        m = min(len(i_s), len(i_d))
        S += list(rng.choice(i_s, m, replace=False))
        D += list(rng.choice(i_d, m, replace=False))
    return np.array(S, int), np.array(D, int)


def r_of(q):
    return float(np.corrcoef(q[0], q[1])[0, 1])


def fmt_p(p):
    return 'p ≤ .001' if p <= .001 else f'p = {p:.3f}'.replace('0.', '.')


def main():
    z = dict(np.load(S2.DATA))
    raw = np.load(ST.STACK, allow_pickle=True).flat[0]
    pos = {u: i for i, u in enumerate(np.asarray(raw['uuids']).astype(str))}
    row = np.array([pos.get(u, -1) for u in z['uuid'].astype(str)])
    lab = np.full(len(row), -1)
    lab[row >= 0] = raw['rm_labels'][row[row >= 0]]
    G = {'sparse': np.isin(lab, ST.SPARSE) & (row >= 0), 'dense': np.isin(lab, ST.DENSE) & (row >= 0)}
    F = flags(z)[:, :, 3]
    nw = np.flatnonzero(z['starts_ms'] + 12.5 <= 150 + 1e-9)
    t = z['starts_ms'] + 6.25
    off = np.cumsum([0] + [raw['len'][k] for k in raw['ttypes']])
    seg = {k: off[i] for i, k in enumerate(raw['ttypes'])}
    MV = [np.asarray(raw[k], float) for k in ('concat_z_train', 'concat_z')]
    lfr = np.log10(np.maximum(np.asarray(raw['fr'], float) / 0.0125, 1e-3))
    rng = np.random.default_rng(SEED)
    res = {}
    fig, axs = plt.subplots(4, 6, figsize=(22, 15), gridspec_kw=dict(height_ratios=[0.8, 1, 1, 0.9]))
    for ti, ty in enumerate(S2.SHORT):
        c = seg[MOVE[ti]] + nw
        q, f, b = {}, {}, {}
        for g in GR:
            sel = np.flatnonzero(F[:, ti] & G[g])
            q[g] = np.stack([t[nw[MV[h][row[sel]][:, c].argmax(1)]] - 150 for h in (0, 1)])
            f[g] = lfr[row[sel]]
            b[g] = np.floor(f[g] / BW).astype(int)
        rs, rd, ns = [], [], []
        for d in range(N_DRAW):
            S, D = match(b['sparse'], b['dense'], rng)
            if d == 0:
                S0, D0 = S, D
            rs.append(r_of(q['sparse'][:, S]))
            rd.append(r_of(q['dense'][:, D]))
            ns.append(len(S))
        # label shuffle within rate bins on draw-0 matched set
        Q = np.concatenate([q['sparse'][:, S0], q['dense'][:, D0]], 1)
        bb = np.concatenate([b['sparse'][S0], b['dense'][D0]])
        n0 = len(S0)
        d0 = r_of(Q[:, n0:]) - r_of(Q[:, :n0])
        null = np.empty(N_SHUF)
        idx = np.arange(2 * n0)
        for k in range(N_SHUF):
            perm = idx.copy()
            for v in np.unique(bb):
                m = idx[bb == v]
                perm[m] = rng.permutation(m)
            Qp = Q[:, perm]
            null[k] = r_of(Qp[:, n0:]) - r_of(Qp[:, :n0])
        p = float((np.sum(np.abs(null) >= abs(d0)) + 1) / (N_SHUF + 1))
        cal = float(np.mean([(np.sum(np.abs(np.delete(null, i)) >= abs(null[i])) + 1) / N_SHUF < .05
                             for i in range(200)]))
        res[ty] = dict(n_unmatched={g: int(q[g].shape[1]) for g in GR}, n_matched_each=int(np.median(ns)),
                       r_unmatched={g: r_of(q[g]) for g in GR},
                       r_matched_median={'sparse': float(np.median(rs)), 'dense': float(np.median(rd))},
                       r_matched_95={'sparse': np.percentile(rs, [2.5, 97.5]).tolist(),
                                     'dense': np.percentile(rd, [2.5, 97.5]).tolist()},
                       median_rate_hz_matched={'sparse': float(10 ** np.median(f['sparse'][S0])),
                                               'dense': float(10 ** np.median(f['dense'][D0]))},
                       diff_draw0=d0, p_shuffle=p, calib_frac_p05=cal)
        print(ty, json.dumps(res[ty]))
        # row 0: rate histograms (unmatched dashed, matched solid)
        ax = axs[0, ti]
        bins = np.arange(-1.5, 2.6, BW)
        for g, ii in zip(GR, (S0, D0)):
            ax.hist(f[g], bins=bins, histtype='step', ls='--', color=ST.COL[g], lw=1, density=True)
            ax.hist(f[g][ii], bins=bins, histtype='step', color=ST.COL[g], lw=1.8, density=True,
                    label=f'{g}, matched n = {len(ii)}')
        ax.set_xticks([-1, 0, 1, 2], ['0.1', '1', '10', '100'])
        ax.set_xlabel('firing rate (Hz)', fontsize=12)
        ax.set_title(f'{ty}', fontsize=15)
        ax.legend(fontsize=8, frameon=False, loc='upper left')
        ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
        # rows 1-2: matched scatter draw 0
        for h, (g, ii) in enumerate(zip(GR, (S0, D0))):
            ax = axs[1 + h, ti]
            x = q[g][:, ii]
            jit = np.random.default_rng(2).uniform(-1, 1, x.shape)
            ax.scatter(x[0] + jit[0], x[1] + jit[1], s=4, alpha=0.4, color=ST.COL[g], lw=0)
            ax.plot([-150, 0], [-150, 0], 'k', lw=0.5)
            ax.set_aspect('equal')
            ax.set_xlim(-150, 0), ax.set_ylim(-150, 0)
            ax.set_xticks([-150, -100, -50, 0])
            ax.set_title(f'{g}, rate-matched: r = {r_of(x):.2f}', fontsize=13)
            ax.set_xlabel('move-aligned odd peak (ms)', fontsize=12)
            if ti == 0:
                ax.set_ylabel('move-aligned\neven peak (ms)', fontsize=12)
        # row 3: r unmatched vs matched
        ax = axs[3, ti]
        for j, g in enumerate(GR):
            rr = rs if g == 'sparse' else rd
            ax.scatter([j - 0.15], [res[ty]['r_unmatched'][g]], marker='o', facecolor='none',
                       edgecolor=ST.COL[g], s=60, label='unmatched' if j == 0 else None)
            lo, hi = np.percentile(rr, [2.5, 97.5])
            ax.errorbar([j + 0.15], [np.median(rr)], yerr=[[np.median(rr) - lo], [hi - np.median(rr)]],
                        fmt='o', color=ST.COL[g], capsize=4, label='rate-matched (95% of draws)' if j == 0 else None)
        ax.set_xticks([0, 1], GR, fontsize=12)
        ax.set_xlim(-0.6, 1.6), ax.set_ylim(0, 1)
        ax.set_ylabel('odd vs even peak r', fontsize=12)
        ax.set_title(fmt_p(p), fontsize=13)
        if ti == 0:
            ax.legend(fontsize=8, frameon=False, loc='upper left')
        for a in axs[:, ti]:
            a.spines[['top', 'right']].set_visible(False)
    axs[0, 0].set_ylabel('density', fontsize=12)
    fig.suptitle('Movement-aligned odd vs even peak agreement, sparse vs dense units passing the ±6.25 ms test '
                 '(stimulus-aligned) in each type, matched on firing rate (Figure 5 rate; 0.1 log10 bins).\n'
                 'Row 1: rates (dashed all, solid one matched draw). Rows 2-3: that draw. Row 4: r unmatched and '
                 'over 200 matching draws; p = label shuffle within rate bins (draw 0).', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / 'oddeven_step3_move_ratematch_w6.25.png', dpi=100)
    json.dump(res, open(OUT / 'oddeven_step3_move_ratematch_w6.25.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
