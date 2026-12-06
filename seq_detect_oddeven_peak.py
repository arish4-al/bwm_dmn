"""Odd vs even peak agreement of units passing the all-trials criterion up to
the peak test (pre-filter + p < .05, no cross-validation), per trial type
(type fixed) and pooled, by Rastermap group.

  odd / even peak  argmax column of the odd- / even-trial summed PETH over
                   the 67 columns inside [0, 150) ms (no wrapped columns;
                   first column on ties; seq_detect_oddeven_stages.oe_peaks)
  distance         |odd start - even start|, ms, linear (no wrap-around)
  agree            distance <= 12.5 ms, and <= 6.25 ms
Units whose odd or even half has no spike in the window have no peak; they
are counted as not agreeing (n_empty reported).

Chance: units with no timing (Poisson spikes at rate r, uniform times on the
0.5 ms grid), selected the same way: pre-filter on all trials, and the
all-trial max in the tail of untimed units with the same r and n (data and
shuffles are exchangeable for such a unit, so the max quantile is 1 - p).
Done per p bin, [.01, .05) and [.001, .01), at the type's median trial count;
p <= .001 needs too many draws and has no chance value. Real units are split
into the same p bins (p <= .001 reported alone).

    /Users/ariliu/opt/anaconda3/envs/iblenv/bin/python seq_detect_oddeven_peak.py
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import seq_detect_step2 as S2
import seq_detect_stages as ST
import seq_detect_oddeven_stages as ST_OE

OUT = S2.OUT / 'oddeven_peak'
NF, WIDTH = 300, 25
STARTS = np.array([25 * j + 4 * k for j in range(12) for k in range(6)])
WS = (12.5, 6.25)
RATES = (2, 5, 10, 20)
NSIM = 20000
PBINS = ((.01, .05), (.001, .01), (0, .001))


NOWRAP = np.flatnonzero(STARTS + WIDTH <= NF)       # 67 columns inside the window


def lin_ms(a, b):
    return np.abs(STARTS[NOWRAP[a]] - STARTS[NOWRAP[b]]) * 0.5


def sim_null(n, r, rng, chunk=200):
    """Per p bin (first two of PBINS): fraction of selected untimed units
    with |odd - even peak| <= W, and the number selected."""
    d_all, top_all = [], []
    mx_all = []
    for _ in range(NSIM // chunk):
        k = rng.poisson(r * 0.15, size=(chunk, n))
        F = np.zeros((chunk, n, NF), np.int16)
        s_i, t_i = np.nonzero(k)
        reps = k[s_i, t_i]
        s_i, t_i = np.repeat(s_i, reps), np.repeat(t_i, reps)
        np.add.at(F, (s_i, t_i, rng.integers(0, NF, len(s_i))), 1)
        So, Se = F[:, 0::2].sum(1), F[:, 1::2].sum(1)

        def cols(S):
            ext = np.concatenate([S, S[:, :WIDTH]], -1)
            cs = np.concatenate([np.zeros((chunk, 1), np.int32), np.cumsum(ext, -1, dtype=np.int32)], -1)
            return cs[:, STARTS + WIDTH] - cs[:, STARTS]
        Co, Ce = cols(So), cols(Se)
        d = lin_ms(Co[:, NOWRAP].argmax(1), Ce[:, NOWRAP].argmax(1))
        d[(So.sum(1) == 0) | (Se.sum(1) == 0)] = np.inf
        d_all.append(d)
        mx_all.append((Co + Ce).max(1))
        top_all.append((k > 0).sum(1) >= max(0.1 * n, 3))
    d, mx, pre = map(np.concatenate, (d_all, mx_all, top_all))
    out = []
    for lo, hi in PBINS[:2]:
        sel = pre & (mx > np.quantile(mx, 1 - hi)) & (mx <= np.quantile(mx, 1 - lo))
        out.append(dict(n=int(sel.sum()), frac=[float((d[sel] <= w).mean()) for w in WS]))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    z6, zp = dict(np.load(S2.DATA)), dict(np.load(S2.DATA_POOLED))
    raw = np.load(ST.STACK, allow_pickle=True).flat[0]
    pos = {u: i for i, u in enumerate(np.asarray(raw['uuids']).astype(str))}
    row = np.array([pos.get(u, -1) for u in z6['uuid'].astype(str)])
    lab = np.full(len(row), -1)
    lab[row >= 0] = raw['rm_labels'][row[row >= 0]]
    cls = np.where(np.isin(lab, ST.SPARSE), 'sparse', np.where(np.isin(lab, ST.DENSE), 'dense', 'other'))
    cls[row < 0] = ''
    types = S2.SHORT + ['pooled']
    rng = np.random.default_rng(0)
    res, dists = {}, {}
    d6, dp = ST_OE.oe_dist(z6), ST_OE.oe_dist(zp)
    DIST = {ty: (dp[:, 0] if ty == 'pooled' else d6[:, t]) for t, ty in enumerate(types)}
    for t, ty in enumerate(types):
        z, ti = (zp, 0) if ty == 'pooled' else (z6, t)
        A = ST.stages_all(z, 'p')[:, ti, 1]                     # pre-filter + p < .05, all trials
        empty = (z['n_active'][:, ti, 1] == 0) | (z['n_active'][:, ti, 2] == 0)
        d = DIST[ty]
        n_med = int(np.median(z['ntr'][row >= 0, ti, 0]))
        res[ty] = dict(median_trials=n_med,
                       null={str(r): sim_null(n_med, r, rng) for r in RATES})
        for g in ST.GROUPS:
            m = (cls == g) & A
            res[ty][g] = dict(n=int(m.sum()), n_empty=int((m & empty).sum()),
                              **{f'n_le_{w}': int((d[m] <= w).sum()) for w in WS},
                              **{f'pct_le_{w}': float(100 * (d[m] <= w).mean()) for w in WS})
            dists[(ty, g)] = d[m]
            pv = z['p'][:, ti, 0]
            res[ty][g]['pbins'] = []
            for lo, hi in PBINS:
                mb = m & (pv < hi) & (pv > lo) if lo > 0 else m & (pv <= .001)
                res[ty][g]['pbins'].append(dict(p=[lo, hi], n=int(mb.sum()),
                                                pct=[float(100 * (d[mb] <= w).mean()) if mb.any() else None
                                                     for w in WS]))
        print(ty, n_med, {g: (res[ty][g]['n'], round(res[ty][g]['pct_le_12.5'], 1),
                              round(res[ty][g]['pct_le_6.25'], 1), res[ty][g]['n_empty'],
                              [(b['n'], b['pct']) for b in res[ty][g]['pbins']])
                          for g in ST.GROUPS})
        print('   null', {r: [(b['n'], [round(100 * f) for f in b['frac']]) for b in v]
                          for r, v in res[ty]['null'].items()})
    json.dump(res, open(OUT / 'oddeven_peak.json', 'w'), indent=1)

    fig, axs = plt.subplots(2, 7, figsize=(19, 6), sharey=True)
    x = np.arange(len(PBINS))
    for j, ty in enumerate(types):
        for i, w in enumerate(WS):
            ax = axs[i, j]
            nl = np.array([[b['frac'][i] for b in v] for v in res[ty]['null'].values()]) * 100
            for k in range(2):
                ax.fill_between([k - .3, k + .3], nl[:, k].min(), nl[:, k].max(), color='0.8', lw=0,
                                label='untimed chance (2–20 Hz)' if k == 0 else None)
            for g in ST.GROUPS:
                y = [b['pct'][i] for b in res[ty][g]['pbins']]
                ax.plot(x, y, 'o-', color=ST.COL[g], ms=4,
                        label=f'{g} (n = {res[ty][g]["n"]:,}, all: {res[ty][g][f"pct_le_{w}"]:.0f}%)')
            ax.set_xticks(x, ['.01–.05', '.001–.01', '≤ .001'], fontsize=8)
            ax.set_ylim(0, 100)
            ax.spines[['top', 'right']].set_visible(False)
            ax.set_title(f'{ty} ({res[ty]["median_trials"]} tr), ±{w} ms', fontsize=9)
            ax.legend(fontsize=5.5, frameon=False, loc='lower right')
            if i == 1:
                ax.set_xlabel('all-trial peak-test p', fontsize=8)
        axs[0, 0].set_ylabel('% with odd and even peaks within ±12.5 ms')
        axs[1, 0].set_ylabel('% within ±6.25 ms')
    fig.suptitle('units passing pre-filter + p < .05 on all trials, split by p; grey = untimed units selected '
                 'the same way at the same p (range over 2–20 Hz; none for p ≤ .001)', fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / 'oddeven_peak.png', dpi=110)


if __name__ == '__main__':
    main()
