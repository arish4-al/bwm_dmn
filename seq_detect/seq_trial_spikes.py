#!/usr/bin/env python3
"""Trial-level spike times for the seq_detect units, LLL and RRR only, so the
held-out width test can be run locally:

  select on the odd half (Q0 + Q2): pre-filter and shuffle test (already in
  seq_detect.npz, set 'odd'), peak agreement Q0 vs Q2 within +-6.25 ms, peak
  at 75-150 ms; measure on the even half (Q1 + Q3): dense spikes thinned to
  the paired sparse unit's count, half-max width around the odd-half peak,
  and the Q1 x Q3 product profile (noise-free in expectation).

Quarters are by position in the type's own trial list, as seq_detect's sets:
odd = positions 0, 2, 4, ... so Q0 = position % 4 == 0, Q2 = % 4 == 2 (odd
half), Q1 = % 4 == 1, Q3 = % 4 == 3 (even half). The quarter of a trial is
position % 4; nothing about the split is fixed here.

Same units, trials and window as seq_detect.py (good units of the 515 stack
insertions, clusters.pqt order by cluster_id; session_events trial lists;
placeholder (NaN) events dropped; [0, 150) ms after stimulus onset on the
0.5 ms grid of the circular world, fine bin = floor(t / 0.5 ms)).

Per shard (one insertion), for each type in KEEP:
  uuid, cluster_id                     (cells,)
  ntr                                  (types,)   trials kept
  {type}_cell, {type}_trial, {type}_fb one entry per spike: cell index,
                                       trial position in the type's list,
                                       fine bin 0..299
stack: all shards -> OUT/seq_trial_spikes.npz (cell indices made global;
       'cell_pid'), and with --verify SEQ_DETECT_NPZ checks that the odd and
       even column means rebuilt from these spikes equal seq_detect's P_circ
       for every unit (same uuid order required).

  python seq_detect/seq_trial_spikes.py compute --out OUT --one-cache-dir DIR
  python seq_detect/seq_trial_spikes.py stack --out OUT --verify DIR/dmn/res/seq_detect/seq_detect.npz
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
from seq_detect import (FINE, INSERTIONS, NF, colsum,  # noqa: E402
                        gather_spikes, session_events)

KEEP = {'LLL': 'stimLbLcL', 'RRR': 'stimRbRcR'}


def per_type(times, cidx, ev):
    ev = ev[np.isfinite(ev)]                                # placeholder trials, as seq_detect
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
        events = session_events(trials_all, eid)
        res = {'uuid': units['uuids'].to_numpy().astype(str), 'cluster_id': ids,
               'types': np.array(list(KEEP))}
        ntr = []
        for short, k in KEEP.items():
            n, c, t, b = per_type(times, cidx, events[k])
            ntr.append(n)
            res[f'{short}_cell'], res[f'{short}_trial'], res[f'{short}_fb'] = c, t, b
        res['ntr'] = np.array(ntr)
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


def stack(args):
    pids = sorted(pd.read_csv(INSERTIONS)['pid'])
    if args.pids:
        pids = [p for p in pids if p in set(args.pids)]
    files = {p: args.out / 'shards' / f'{p}.npz' for p in pids}
    missing = [p for p, f in files.items() if not f.exists()]
    if missing:
        raise SystemExit(f'{len(missing)} insertions not computed, e.g. {missing[:3]}')
    acc = {k: [] for k in ('uuid', 'cluster_id', 'cell_pid', 'ntr')}
    sp = {s: {x: [] for x in ('cell', 'trial', 'fb')} for s in KEEP}
    off = 0
    for p, f in files.items():
        z = np.load(f)
        nc = len(z['uuid'])
        acc['uuid'].append(z['uuid']), acc['cluster_id'].append(z['cluster_id'])
        acc['cell_pid'].append(np.full(nc, p)), acc['ntr'].append(np.broadcast_to(z['ntr'], (nc, len(KEEP))))
        for s in KEEP:
            sp[s]['cell'].append(z[f'{s}_cell'].astype(np.int32) + off)
            sp[s]['trial'].append(z[f'{s}_trial']), sp[s]['fb'].append(z[f'{s}_fb'])
        off += nc
    out = {k: np.concatenate(v) for k, v in acc.items()}
    for s in KEEP:
        for x in ('cell', 'trial', 'fb'):
            out[f'{s}_{x}'] = np.concatenate(sp[s][x])
    if args.verify:
        z = np.load(args.verify)
        if not np.array_equal(z['uuid'].astype(str), out['uuid'].astype(str)):
            raise SystemExit('uuid order differs from the seq_detect stack')
        worst = 0.0
        for j, (s, k) in enumerate(KEEP.items()):
            ti = list(z['types']).index(k)
            for a in range(0, off, 5000):                   # blocks of cells (memory)
                b = min(off, a + 5000)
                m = (out[f'{s}_cell'] >= a) & (out[f'{s}_cell'] < b)
                ntr = out['ntr'][a:b, j]
                P = np.full((2, b - a, 72), np.nan, np.float32)
                cell, trial, fb = out[f'{s}_cell'][m] - a, out[f'{s}_trial'][m], out[f'{s}_fb'][m]
                for n in np.unique(ntr):                     # trial count is per insertion
                    rows = np.flatnonzero(ntr == n)
                    mm = np.isin(cell, rows)
                    P[:, rows] = rebuild_pcirc(np.searchsorted(rows, cell[mm]), trial[mm], fb[mm],
                                               len(rows), int(n))[:, :]
                ref = z['P_circ'][:, a:b, ti]
                d = np.nanmax(np.abs(P - ref), initial=0)
                if not (np.isnan(P) == np.isnan(ref)).all():
                    raise SystemExit(f'{s}: NaN pattern differs from P_circ (cells {a}-{b})')
                worst = max(worst, float(d))
        print(f'verify: max |rebuilt - P_circ| = {worst:.2e}')
        if worst > 1e-5:
            raise SystemExit('rebuilt odd/even PETHs differ from seq_detect P_circ')
    f = args.out / 'seq_trial_spikes.npz'
    np.savez_compressed(f, **out, types=np.array(list(KEEP)), fine_ms=FINE * 1e3, nf=NF)
    print(f'{off} cells from {len(pids)} insertions, '
          + ', '.join(f'{s} {len(out[f"{s}_fb"])} spikes' for s in KEEP) + f' -> {f}')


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
    s.add_argument('--verify', type=Path)
    a = ap.parse_args()
    compute(a) if a.cmd == 'compute' else stack(a)


if __name__ == '__main__':
    main()
