#!/usr/bin/env python3
"""Trial-level spike times for the seq_detect units, all six trial types
(chg, LLL, LRL, RRR, RLR, mis), aligned to stimulus onset ([0, 150) ms) and to
first movement ([-150, 0) ms), so quarter-split held-out analyses can be run
locally:

  select on the odd half (Q0 + Q2): pre-filter, shuffle test, peak agreement
  Q0 vs Q2 within +-6.25 ms; measure on the even half (Q1 + Q3): rasters,
  peak reliability, movement locking, widths.

Quarters are by position in the type's own trial list, as seq_detect's sets:
odd = positions 0, 2, 4, ... so Q0 = position % 4 == 0, Q2 = % 4 == 2 (odd
half), Q1 = % 4 == 1, Q3 = % 4 == 3 (even half). The quarter of a trial is
position % 4; nothing about the split is fixed here.

Same units, trials and windows as seq_detect.py (good units of the 515 stack
insertions, clusters.pqt order by cluster_id; session_events trial lists;
placeholder (NaN) events dropped; fine bin = floor(t / 0.5 ms) from the
window start). Stimulus: window start = stimulus onset (as seq_detect.py).
Movement: window start = first movement - 150 ms (as seq_detect.py --align
move), so fine bin 0..299 is -150..0 ms from first movement.

Keys: stimulus-aligned keys have no prefix (as the LLL / RRR export), movement
keys the prefix 'mv_'. Positions are in each alignment's own trial list (what
seq_detect's odd / even sets use); tsess maps them to session trials, so
quarters can be taken from the stimulus list for both alignments.

Per shard (one insertion), for each type in KEEP and A in ('', 'mv_'):
  uuid, cluster_id                     (cells,)
  {A}ntr                               (types,)   trials kept
  {A}{type}_cell, _trial, _fb          one entry per spike: cell index,
                                       trial position in the type's list,
                                       fine bin 0..299
  {A}{type}_tsess                      (trials,) session trial index of
                                       each list position
stack: all shards -> OUT/seq_trial_spikes.npz (cell indices made global;
       'cell_pid'; tsess concatenated over insertions in 'pids' order with
       offsets {A}{type}_tsess_off, (insertions + 1,)). --verify and
       --verify-move check that the odd and even column means rebuilt from
       these spikes equal seq_detect's P_circ for every unit and type (same
       uuid order required).

  python seq_detect/seq_trial_spikes.py compute --out OUT --one-cache-dir DIR
  python seq_detect/seq_trial_spikes.py stack --out OUT --verify DIR/dmn/res/seq_detect/seq_detect.npz \
      --verify-move DIR/dmn/res/seq_detect_move/seq_detect.npz
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from seq_detect import (FINE, INSERTIONS, MOVE_PRE, NF, SAT, TYPES,  # noqa: E402
                        colsum, gather_spikes, session_events, trial_types)

KEEP = {'chg': 'block_change_s', 'LLL': 'stimLbLcL', 'LRL': 'stimLbRcL', 'RRR': 'stimRbRcR',
        'RLR': 'stimRbLcR', 'mis': 'mistake_s'}
assert list(KEEP.values()) == TYPES
ALIGN = {'': 'stim', 'mv_': 'move'}


def type_trials(trials_all, eid, align):
    """{type: session trial index of each kept trial, list order}, the trials
    of seq_detect.session_events(trials_all, eid, align=align) (checked)."""
    trials = trials_all[trials_all['eid'] == eid].reset_index(drop=True)
    mask = trials['bwm_include'].to_numpy().astype(bool)
    for s_ in SAT:
        mask &= ~trials[s_].to_numpy().astype(bool)
    tts = trial_types(trials, mask)
    ev_all = (trials['firstMovement_times'].to_numpy() - MOVE_PRE if align == 'move'
              else trials['stimOn_times'].to_numpy())
    ref = session_events(trials_all, eid, align=align)
    out = {}
    for k in TYPES:
        idx = np.where(np.asarray(tts[k][1], bool))[0]
        idx = idx[np.isfinite(ev_all[idx])]
        e = ref[k][np.isfinite(ref[k])]
        if not np.array_equal(ev_all[idx], e):
            raise RuntimeError(f'{eid} {k} {align}: trial list differs from session_events')
        out[k] = idx
    return out, ev_all


def per_type(times, cidx, ev):
    tr, ci, t_abs = gather_spikes(times, cidx, ev)
    rel_t = t_abs - ev[tr]
    w = rel_t < NF * FINE
    fb = np.minimum(np.floor(rel_t[w] / FINE).astype(np.int64), NF - 1)
    return len(ev), ci[w].astype(np.int32), tr[w].astype(np.int16), fb.astype(np.int16)


def compute(args):
    one_dir = Path(args.one_cache_dir or os.environ['ONE_CACHE_DIR'])
    cache_dir = one_dir / 'manifold' / 'insertion_cache'
    ins = pd.read_csv(INSERTIONS).set_index('pid')
    pids = sorted(ins.index)
    mine = pids[args.shard::args.n_shards]
    if args.pids:
        mine = [p for p in pids if p in set(args.pids)]
    out = args.out / 'shards'
    out.mkdir(parents=True, exist_ok=True)
    print(f'shard {args.shard}/{args.n_shards}: {len(mine)} of {len(pids)} insertions', flush=True)
    cl = pd.read_parquet(args.clusters or one_dir / 'bwm_tables' / 'clusters.pqt',
                         columns=['uuids', 'cluster_id', 'pid', 'label'])
    cl = cl[(cl['label'] == 1) & cl['pid'].isin(mine)]
    trials_all = pd.read_parquet(args.trials or one_dir / 'bwm_tables' / 'trials.pqt')
    trials_all['eid'] = trials_all['eid'].astype(str)
    for i, pid in enumerate(mine):
        f = out / f'{pid}.npz'
        if f.exists() and not args.force:
            continue
        t0 = time.time()
        units = cl[cl['pid'] == pid].sort_values('cluster_id')
        if units.empty:
            raise RuntimeError(f'{pid}: no good units in clusters.pqt')
        eid, probe = str(ins.loc[pid, 'eid']), str(ins.loc[pid, 'probe'])
        cpath = cache_dir / f'{eid}_{probe}.npy'
        cache = np.load(cpath, allow_pickle=True).item()
        if str(cache['pid']) != pid:
            raise RuntimeError(f'{cpath.name} holds pid {cache["pid"]}, expected {pid}')
        ids = units['cluster_id'].to_numpy().astype(np.int64)
        if not np.isin(ids, cache['clusters']['cluster_id']).all():
            raise RuntimeError(f'{pid}: cells missing from the insertion cache')
        clus = cache['clusters']['cluster_id'][cache['spikes']['clusters']]
        keep = np.isin(clus, ids)
        times, clus = cache['spikes']['times'][keep], clus[keep]
        del cache
        if np.any(np.diff(times) < 0):
            raise RuntimeError(f'{pid}: spike times not sorted')
        cidx = np.searchsorted(ids, clus)
        res = {'uuid': units['uuids'].to_numpy().astype(str), 'cluster_id': ids,
               'types': np.array(list(KEEP))}
        for A, al in ALIGN.items():
            idx, ev_all = type_trials(trials_all, eid, al)
            ntr = []
            for short, k in KEEP.items():
                n, c, t, b = per_type(times, cidx, ev_all[idx[k]])
                ntr.append(n)
                res[f'{A}{short}_cell'], res[f'{A}{short}_trial'], res[f'{A}{short}_fb'] = c, t, b
                res[f'{A}{short}_tsess'] = idx[k].astype(np.int32)
            res[f'{A}ntr'] = np.array(ntr)
        tmp = f.with_name(f'{f.stem}.tmp{os.getpid()}.npz')
        np.savez_compressed(tmp, **res)
        os.replace(tmp, f)
        print(f'[{i + 1}/{len(mine)}] {pid} {len(ids)} cells, {time.time() - t0:.1f} s', flush=True)


def rebuild_pcirc(cell, trial, fb, n_cells, n):
    """Odd / even column means (2, cells, 72), as seq_detect's P_circ."""
    out = np.full((2, n_cells, 72), np.nan, np.float32)
    for h in (0, 1):
        m = trial % 2 == h
        nt = len(range(h, n, 2))
        if nt == 0:
            continue
        S = np.bincount(cell[m] * NF + fb[m], minlength=n_cells * NF).reshape(n_cells, NF)
        out[h] = colsum(S) / nt
    return out


def verify(out, path, A, n_cells):
    """Max |odd / even column means rebuilt from the spikes - P_circ| over all
    units and types of one alignment."""
    z = np.load(path)
    if not np.array_equal(z['uuid'].astype(str), out['uuid'].astype(str)):
        raise SystemExit(f'{path}: uuid order differs from the seq_detect stack')
    al = str(z['align']) if 'align' in z.files else 'stim'
    if al != ALIGN[A]:
        raise SystemExit(f'{path}: align {al}, expected {ALIGN[A]}')
    worst = 0.0
    for j, (s, k) in enumerate(KEEP.items()):
        ti = list(z['types']).index(k)
        if not np.array_equal(z['ntr'][:, ti, 0], out[f'{A}ntr'][:, j]):
            raise SystemExit(f'{A}{s}: trial counts differ from {path}')
        for a in range(0, n_cells, 5000):                   # blocks of cells (memory)
            b = min(n_cells, a + 5000)
            m = (out[f'{A}{s}_cell'] >= a) & (out[f'{A}{s}_cell'] < b)
            ntr = out[f'{A}ntr'][a:b, j]
            P = np.full((2, b - a, 72), np.nan, np.float32)
            cell, trial, fb = out[f'{A}{s}_cell'][m] - a, out[f'{A}{s}_trial'][m], out[f'{A}{s}_fb'][m]
            for n in np.unique(ntr):                         # trial count is per insertion
                rows = np.flatnonzero(ntr == n)
                mm = np.isin(cell, rows)
                P[:, rows] = rebuild_pcirc(np.searchsorted(rows, cell[mm]), trial[mm], fb[mm],
                                           len(rows), int(n))[:, :]
            ref = z['P_circ'][:, a:b, ti]
            if not (np.isnan(P) == np.isnan(ref)).all():
                raise SystemExit(f'{A}{s}: NaN pattern differs from P_circ (cells {a}-{b})')
            worst = max(worst, float(np.nanmax(np.abs(P - ref), initial=0)))
    print(f'verify {ALIGN[A]}: max |rebuilt - P_circ| = {worst:.2e}', flush=True)
    if worst > 1e-5:
        raise SystemExit(f'{ALIGN[A]}: rebuilt odd/even PETHs differ from seq_detect P_circ')


def stack(args):
    pids = sorted(pd.read_csv(INSERTIONS)['pid'])
    if args.pids:
        pids = [p for p in pids if p in set(args.pids)]
    files = {p: args.out / 'shards' / f'{p}.npz' for p in pids}
    missing = [p for p, f in files.items() if not f.exists()]
    if missing:
        raise SystemExit(f'{len(missing)} insertions not computed, e.g. {missing[:3]}')
    acc = {k: [] for k in ('uuid', 'cluster_id', 'cell_pid')}
    for A in ALIGN:
        acc[f'{A}ntr'] = []
    sp = {f'{A}{s}': {x: [] for x in ('cell', 'trial', 'fb', 'tsess')} for A in ALIGN for s in KEEP}
    off = 0
    for p, f in files.items():
        z = np.load(f)
        if list(z['types']) != list(KEEP) or 'mv_ntr' not in z.files:
            raise SystemExit(f'{f}: shard from an older export (types {list(z["types"])}); rerun compute --force')
        nc = len(z['uuid'])
        acc['uuid'].append(z['uuid']), acc['cluster_id'].append(z['cluster_id'])
        acc['cell_pid'].append(np.full(nc, p))
        for A in ALIGN:
            acc[f'{A}ntr'].append(np.broadcast_to(z[f'{A}ntr'], (nc, len(KEEP))))
        for key, d in sp.items():
            d['cell'].append(z[f'{key}_cell'].astype(np.int32) + off)
            d['trial'].append(z[f'{key}_trial']), d['fb'].append(z[f'{key}_fb'])
            d['tsess'].append(z[f'{key}_tsess'])
        off += nc
    out = {k: np.concatenate(v) for k, v in acc.items()}
    for key, d in sp.items():
        for x in ('cell', 'trial', 'fb', 'tsess'):
            out[f'{key}_{x}'] = np.concatenate(d[x])
        out[f'{key}_tsess_off'] = np.concatenate([[0], np.cumsum([len(v) for v in d['tsess']])])
    for A, path in (('', args.verify), ('mv_', args.verify_move)):
        if path:
            verify(out, path, A, off)
    f = args.out / 'seq_trial_spikes.npz'
    np.savez_compressed(f, **out, types=np.array(list(KEEP)), pids=np.array(pids), fine_ms=FINE * 1e3, nf=NF)
    print(f'{off} cells from {len(pids)} insertions, '
          + ', '.join(f'{key} {len(out[f"{key}_fb"])}' for key in sp) + f' spikes -> {f}')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('compute')
    c.add_argument('--out', type=Path, required=True)
    c.add_argument('--one-cache-dir', type=Path)
    c.add_argument('--clusters', type=Path)
    c.add_argument('--trials', type=Path)
    c.add_argument('--shard', type=int, default=0)
    c.add_argument('--n-shards', type=int, default=1)
    c.add_argument('--pids', nargs='*')
    c.add_argument('--force', action='store_true')
    s = sub.add_parser('stack')
    s.add_argument('--out', type=Path, required=True)
    s.add_argument('--pids', nargs='*')
    s.add_argument('--verify', type=Path, help='seq_detect.npz, stimulus-aligned per-type run')
    s.add_argument('--verify-move', type=Path, help='seq_detect.npz of the per-type --align move run')
    a = ap.parse_args()
    compute(a) if a.cmd == 'compute' else stack(a)


if __name__ == '__main__':
    main()
