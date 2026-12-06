"""Reliability and firing rate of sparse, dense and other units passing the
+-6.25 ms test (pre-filter + p < .05 + odd/even peaks within +-6.25 ms, all
trials; seq_detect_oddeven_stages.flags) in >= 1 of the six trial types.

  reliability  Figure 5's measure (fig5_latency_panels.py, fig5_v2.concordant_rel):
               Pearson r per unit between the odd-trial and even-trial PETHs
               (CV Rastermap stack X_odd, X_even), each averaged over the two
               concordant stimulus types (stimLbLcL, stimRbRcR; 72 bins, 0-150 ms).
  firing rate  stack 'fr' (mean count per 12.5 ms bin over the stack) x 80, in Hz.
p: two-sided Mann-Whitney U per pair of groups (project convention).

    /Users/ariliu/opt/anaconda3/envs/iblenv/bin/python seq_detect_oddeven_relfr.py
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import mannwhitneyu

import seq_detect_step2 as S2
import seq_detect_stages as ST
from seq_detect_oddeven_stages import flags

OUT = S2.OUT / 'oddeven_relfr'
GR = ['sparse', 'dense', 'other']
PAIRS = [('sparse', 'dense'), ('sparse', 'other'), ('dense', 'other')]
SEL = ['stimLbLcL', 'stimRbRcR']


def rowcorr(a, b):
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-12)


def fmt_p(p):
    return '≤ .001' if p <= .001 else f'{p:.3f}'.lstrip('0')


def main():
    for f in OUT.glob('*'):
        f.unlink()
    OUT.mkdir(parents=True, exist_ok=True)
    z = dict(np.load(S2.DATA))
    raw = np.load(ST.STACK, allow_pickle=True).flat[0]
    pos = {u: i for i, u in enumerate(np.asarray(raw['uuids']).astype(str))}
    row = np.array([pos.get(u, -1) for u in z['uuid'].astype(str)])
    lab = np.full(len(row), -1)
    lab[row >= 0] = raw['rm_labels'][row[row >= 0]]
    cls = np.where(np.isin(lab, ST.SPARSE), 'sparse', np.where(np.isin(lab, ST.DENSE), 'dense', 'other'))
    cls[row < 0] = ''
    passing = flags(z)[:, :, 3].any(1)

    names = list(raw['len'])
    start = np.cumsum([0] + [raw['len'][k] for k in names])
    seg = lambda t: slice(start[names.index(t)], start[names.index(t) + 1])
    so = np.mean([np.asarray(raw['X_odd'][:, seg(t)], float) for t in SEL], 0)
    se = np.mean([np.asarray(raw['X_even'][:, seg(t)], float) for t in SEL], 0)
    rel_all = rowcorr(so, se)
    fr_all = np.asarray(raw['fr'], float) / 0.0125

    v = {}
    for g in GR:
        r = row[(cls == g) & passing]
        v[g] = dict(reliability=rel_all[r], rate=fr_all[r])
    res = {}
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, (nm, bins, xl) in zip(axs, (
            ('reliability', np.linspace(-0.4, 1, 57), 'odd/even reliability, 2 concordant types (r per unit)'),
            ('rate', np.linspace(-1.5, 2.5, 49), 'firing rate (Hz)'))):
        res[nm] = dict(n={g: int(len(v[g][nm])) for g in GR},
                       median={g: float(np.median(v[g][nm])) for g in GR},
                       q={g: np.percentile(v[g][nm], [25, 75]).tolist() for g in GR},
                       p_mwu={f'{a}-{b}': float(mannwhitneyu(v[a][nm], v[b][nm]).pvalue) for a, b in PAIRS})
        for g in GR:
            x = v[g][nm] if nm == 'reliability' else np.log10(np.maximum(v[g][nm], 1e-3))
            med = np.median(v[g][nm])
            ax.hist(np.clip(x, bins[0], bins[-1]), bins=bins, density=True, histtype='step', lw=1.8,
                    color=ST.COL[g], label=f'{g} (n = {len(x):,}), median {med:.2f}' if nm == 'reliability'
                    else f'{g} (n = {len(x):,}), median {med:.1f} Hz')
            ax.axvline(med if nm == 'reliability' else np.log10(med), color=ST.COL[g], ls=':', lw=1.2)
        if nm == 'rate':
            ax.set_xticks([-1, 0, 1, 2], ['0.1', '1', '10', '100'])
        ax.set_xlabel(xl, fontsize=13)
        ax.set_ylabel('density', fontsize=13)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
        ax.legend(fontsize=10, frameon=False, loc='upper left')
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(labelsize=11)
    fig.suptitle('Units passing pre-filter + p < .05 with odd/even peaks within ±6.25 ms in ≥ 1 of the six types.\n'
                 'Left: Figure 5 reliability; right: firing rate (log x, density per log10 unit). Dotted: medians.',
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / 'oddeven_relfr_w6.25.png', dpi=120)
    json.dump(res, open(OUT / 'oddeven_relfr_w6.25.json', 'w'), indent=1)
    for nm in res:
        d = res[nm]
        print(nm, d['n'], {g: round(d['median'][g], 3) for g in GR},
              {g: [round(x, 3) for x in d['q'][g]] for g in GR}, {k: fmt_p(p) for k, p in d['p_mwu'].items()})


if __name__ == '__main__':
    main()
