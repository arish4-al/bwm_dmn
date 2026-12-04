"""Single-trial peak reliability of the units passing the pre-filter and the
peak test on all trials, per trial type (six-type stimulus-aligned run).

Units, per type t: pre-filter (spikes in [0, 150) ms on >= max(10%, 3) of
all trials of t) and p < .05 on all trials of t (seq_detect.npz).
Test 1: >= 20% of all trials of t have their single-trial peak within
        +-W of the all-trial peak.
Test 2: >= 20% of even trials of t have their peak within +-W of the
        odd-trial peak.
W = 12.5, 6.25, 3.125 ms (tol_ms in the npz).
Null: the same tests with every trial circularly shifted on its own
(seq_trial_peak.npz, N_NULL draws; reported as the mean pass rate over draws).

    /Users/ariliu/opt/anaconda3/envs/iblenv/bin/python seq_detect_trial_peak.py [TRIAL_PEAK_NPZ]
Output: journals/figs/seq_detect/trial_peak_w{W}.png (one per window), trial_peak.json
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import seq_detect_step2 as S2

TP = Path(sys.argv[1]) if len(sys.argv) > 1 else \
    S2.DATA.parent.parent / 'seq_trial_peak' / 'seq_trial_peak.npz'
OUT = Path('journals/figs/seq_detect')
NAMES = {'block_change_s': 'chg', 'stimLbLcL': 'LLL', 'stimLbRcL': 'LRL',
         'stimRbRcR': 'RRR', 'stimRbLcR': 'RLR', 'mistake_s': 'mis'}
THR = 0.2


def main():
    t = dict(np.load(TP))
    z = np.load(S2.DATA)
    if list(t['types']) != list(z['types']):
        raise RuntimeError('type order differs')
    idx = {u: i for i, u in enumerate(z['uuid'])}
    m = np.array([u in idx for u in t['uuid']])
    ii = np.array([idx[u] for u in t['uuid'][m]])
    if not (t['pk_all'][m] == z['peak'][ii][:, :, 0]).all():
        raise RuntimeError('all-trial peaks differ from seq_detect.npz')
    if not (t['pk_odd'][m] == z['peak'][ii][:, :, 1]).all():
        raise RuntimeError('odd-trial peaks differ from seq_detect.npz')
    ntr, nact, p = z['ntr'][ii].astype(float), z['n_active'][ii], z['p'][ii]
    sel = (nact[:, :, 0] >= np.maximum(.1 * ntr[:, :, 0], 3)) & (p[:, :, 0] < S2.ALPHA)
    ntr_t = t['ntr'][m]
    rows = []
    bins = np.linspace(0, 1, 41)
    for wi, wms in enumerate(t['tol_ms']):
        fig, ax = plt.subplots(2, 6, figsize=(16, 5.5), sharex=True)
        for j, ty in enumerate(t['types']):
            s = sel[:, j]
            r = dict(window_ms=float(wms), type=NAMES[ty], units=int(s.sum()),
                     trials_median=float(np.median(ntr_t[s, j, 0])),
                     even_trials_median=float(np.median(ntr_t[s, j, 2])))
            for k, key in enumerate(['all', 'eo']):
                real = t[f'frac_{key}'][m][s, j, wi]
                null = t[f'null_{key}'][m][s, j, wi]       # (units, draws)
                r[f'test{k + 1}'] = float(np.mean(real >= THR))
                r[f'test{k + 1}_n'] = int(np.sum(real >= THR))
                r[f'test{k + 1}_null'] = float(np.mean(null >= THR))
                a = ax[k, j]
                a.hist(null.ravel(), bins, density=True, color='0.6', alpha=.6, label='shuffled trials')
                a.hist(real, bins, density=True, histtype='step', color='C3', lw=1.5, label='data')
                a.axvline(THR, color='k', ls='--', lw=.8)
                a.set_title(f'{NAMES[ty]}: {100 * r[f"test{k + 1}"]:.0f}% '
                            f'(null {100 * r[f"test{k + 1}_null"]:.0f}%)', fontsize=9)
                a.set_yticks([])
            rows.append(r)
        ax[0, 0].set_ylabel('test 1: all trials,\nnear all-trial peak')
        ax[1, 0].set_ylabel('test 2: even trials,\nnear odd-trial peak')
        for a in ax[1]:
            a.set_xlabel(f'fraction of trials with peak\nwithin ±{wms:g} ms')
        ax[0, -1].legend(fontsize=7, frameon=False)
        fig.suptitle(f'±{wms:g} ms. Units passing pre-filter + peak test (all trials), per type; '
                     'title: % with fraction ≥ 0.2 (dashed)', fontsize=10)
        fig.tight_layout()
        fig.savefig(OUT / f'trial_peak_w{wms:g}.png', dpi=130)
        plt.close(fig)
    json.dump(rows, open(OUT / 'trial_peak.json', 'w'), indent=1)
    print(f'{"W ms":>6s} {"type":5s} {"units":>6s} {"trials":>6s} {"test1":>7s} {"null":>6s} {"test2":>7s} {"null":>6s}')
    for r in rows:
        print(f'{r["window_ms"]:6g} {r["type"]:5s} {r["units"]:6d} {r["trials_median"]:6.0f} '
              f'{100 * r["test1"]:6.1f}% {100 * r["test1_null"]:5.1f}% '
              f'{100 * r["test2"]:6.1f}% {100 * r["test2_null"]:5.1f}%')

if __name__ == '__main__':
    main()
