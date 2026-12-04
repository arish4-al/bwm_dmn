#!/usr/bin/env python3
"""Single-trial peak reliability for the seq_detect units (six stimulus-
aligned types, [0, 150) ms, same trials, columns and odd/even sets as
seq_detect.py).

Per unit, type and trial:
  trial peak   centre of the max column of that trial's 72 circular 12.5 ms
               boxcar counts (seq_detect columns). Ties: the tied columns form
               one or more circular runs; one run is drawn at random (seeded)
               and its midpoint is the peak. A trial with no spike in
               [0, 150) ms has no peak and counts as a miss.
  ref peaks    'all': centre of the max column of the all-trial sum (equals
               seq_detect 'peak' set all); 'odd': of the odd-trial sum.
  frac_all     fraction of ALL trials whose peak is within +-W (circular) of
               the all-trial peak                             (test 1)
  frac_eo      fraction of EVEN trials whose peak is within +-W of the
               odd-trial peak                                (test 2)
               W in TOL_MS = 12.5, 6.25, 3.125 ms (last axis of the arrays).
               Trial peaks sit on a 1 ms grid (column starts every 2 ms,
               midpoints of tied runs); a single spike's peak is off by up to
               about 1 ms, which matters at +-3.125 ms.
  null         N_NULL draws; every trial circularly shifted on its own by a
               random offset on the 0.5 ms grid (as the seq_detect shuffle),
               reference peaks and trial peaks recomputed, same fractions.

Inputs and sharding as seq_detect.py (insertion cache, trials.pqt,
clusters.pqt; no ONE, no Alyx).

  python seq_detect/seq_trial_peak.py compute --shard 0 --n-shards 16 --out OUT
  python seq_detect/seq_trial_peak.py stack --out OUT
"""

import argparse
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from seq_detect import (FINE, INSERTIONS, NF, STARTS, TYPES, WIDTH,  # noqa: E402
                        colsum, gather_spikes, session_events)

TOL_MS = (12.5, 6.25, 3.125)
TOL = np.array(TOL_MS) / (FINE * 1e3)   # fine bins: 25, 12.5, 6.25
N_NULL = 20
CENTRE = (STARTS + WIDTH / 2) % NF          # column centres, fine bins


def trial_peaks(Ct, rng):
    """(n, cells, 72) column counts -> (n, cells) peak time in fine bins
    (NaN: no spike). Ties: a random circular run of max columns, its midpoint."""
    sh = Ct.shape[:-1]
    C = Ct.reshape(-1, Ct.shape[-1])
    mx = C.max(1)
    out = np.full(len(C), np.nan)
    ok = mx > 0
    M = C[ok] == mx[ok, None]
    start = M & ~np.roll(M, 1, axis=1)
    nr = start.sum(1)
    full = nr == 0                                    # every column tied (no run start)
    nr = np.maximum(nr, 1)
    k = np.floor(rng.random(len(M)) * nr).astype(int)
    s = np.argmax(np.cumsum(start, 1) == (k + 1)[:, None], 1)
    idx = (s[:, None] + np.arange(M.shape[1])) % M.shape[1]
    Mr = np.take_along_axis(M, idx, 1)
    ln = np.where(Mr.all(1), M.shape[1], np.argmin(Mr, 1))
    e = (s + ln - 1) % M.shape[1]
    t0, t1 = CENTRE[s], CENTRE[e]
    t = (t0 + ((t1 - t0) % NF) / 2) % NF
    t[full] = np.nan                                  # flat trial: no peak
    out[ok] = t
    return out.reshape(sh)


def circ_dist(a, b):
    d = np.abs(a - b) % NF
    return np.minimum(d, NF - d)


def fractions(F, odd, even, rng):
    """F (n, cells, NF) fine counts -> frac_all, frac_eo (cells, windows),
    ref peak columns (cells,)."""
    Ct = colsum(F)                                    # (n, cells, 72)
    tp = trial_peaks(Ct, rng)
    ref_all = CENTRE[Ct.sum(0).argmax(-1)]
    ref_odd = CENTRE[Ct[odd].sum(0).argmax(-1)]
    with np.errstate(invalid='ignore'):               # NaN (no spike) -> miss
        near_all = circ_dist(tp, ref_all[None])[..., None] <= TOL
        near_eo = circ_dist(tp[even], ref_odd[None])[..., None] <= TOL
    nan = np.full((F.shape[1], len(TOL)), np.nan)
    f_all = near_all.mean(0) if len(tp) else nan
    f_eo = near_eo.mean(0) if len(even) else nan
    return f_all, f_eo, Ct.sum(0).argmax(-1), Ct[odd].sum(0).argmax(-1)


def per_type(times, cidx, n_c, ev, rng):
    ev = ev[np.isfinite(ev)]
    n = len(ev)
    odd, even = np.arange(0, n, 2), np.arange(1, n, 2)
    tr, ci, t_abs = gather_spikes(times, cidx, ev)
    rel_t = t_abs - ev[tr]
    w = rel_t < NF * FINE
    fb = np.minimum(np.floor(rel_t[w] / FINE).astype(np.int64), NF - 1)
    trw, ciw = tr[w], ci[w]
    F = np.bincount((trw * n_c + ciw) * NF + fb,
                    minlength=n * n_c * NF).reshape(n, n_c, NF).astype(np.int32)
    fa, fe, pk_all, pk_odd = fractions(F, odd, even, rng)
    na, ne = np.empty((n_c, len(TOL), N_NULL)), np.empty((n_c, len(TOL), N_NULL))
    for d in range(N_NULL):
        shift = rng.integers(0, NF, size=n)
        Fs = np.bincount((trw * n_c + ciw) * NF + (fb + shift[trw]) % NF,
                         minlength=n * n_c * NF).reshape(n, n_c, NF)
        na[..., d], ne[..., d], _, _ = fractions(Fs, odd, even, rng)
    return dict(frac_all=fa, frac_eo=fe, null_all=na, null_eo=ne,
                pk_all=pk_all, pk_odd=pk_odd, ntr=np.array([n, len(odd), len(even)]))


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
        if not cpath.exists():
            raise FileNotFoundError(f'no insertion cache for {pid}: {cpath}')
        cache = np.load(cpath, allow_pickle=True).item()
        if str(cache['pid']) != pid:
            raise RuntimeError(f'{eid}_{probe}: pid {cache["pid"]}, expected {pid}')
        ids = units['cluster_id'].to_numpy().astype(np.int64)
        if len(np.unique(ids)) != len(ids):
            raise RuntimeError(f'{pid}: duplicate cluster ids')
        if not np.isin(ids, cache['clusters']['cluster_id']).all():
            raise RuntimeError(f'{pid}: cells missing from the insertion cache')
        clus = cache['clusters']['cluster_id'][cache['spikes']['clusters']]
        keep = np.isin(clus, ids)
        times, clus = cache['spikes']['times'][keep], clus[keep]
        del cache
        if np.any(np.diff(times) < 0):
            raise RuntimeError(f'{pid}: spike times not sorted')
        cidx = np.searchsorted(ids, clus)
        n_c = len(ids)
        events = session_events(trials_all, eid)
        seed = zlib.crc32(pid.encode())
        R = {k: per_type(times, cidx, n_c, events[k],
                         np.random.default_rng([seed, TYPES.index(k), 202]))
             for k in TYPES}

        def st(key):
            return np.stack([R[k][key] for k in TYPES], 1)
        res = dict(uuid=units['uuids'].to_numpy().astype(str), types=np.array(TYPES),
                   ntr=np.stack([R[k]['ntr'] for k in TYPES]),
                   frac_all=st('frac_all').astype(np.float32),
                   frac_eo=st('frac_eo').astype(np.float32),
                   null_all=st('null_all').astype(np.float32),
                   null_eo=st('null_eo').astype(np.float32),
                   pk_all=st('pk_all').astype(np.int16), pk_odd=st('pk_odd').astype(np.int16))
        tmp = f.with_name(f'{f.stem}.tmp{os.getpid()}.npz')
        np.savez_compressed(tmp, **res)
        os.replace(tmp, f)
        print(f'[{i + 1}/{len(mine)}] {pid} {n_c} cells, {time.time() - t0:.1f} s', flush=True)


def stack(args):
    pids = sorted(pd.read_csv(INSERTIONS)['pid'])
    if args.pids:
        pids = [p for p in pids if p in set(args.pids)]
    files = [args.out / 'shards' / f'{p}.npz' for p in pids]
    missing = [f for f in files if not f.exists()]
    if missing:
        raise SystemExit(f'{len(missing)} insertions not computed, e.g. {missing[:3]}')
    keys = ['uuid', 'frac_all', 'frac_eo', 'null_all', 'null_eo', 'pk_all', 'pk_odd']
    acc = {k: [] for k in keys + ['ntr']}
    for f in files:
        z = np.load(f)
        for k in keys:
            acc[k].append(z[k])
        acc['ntr'].append(np.broadcast_to(z['ntr'], (len(z['uuid']),) + z['ntr'].shape))
    res = {k: np.concatenate(v) for k, v in acc.items()}
    np.savez_compressed(args.out / 'seq_trial_peak.npz', **res, types=np.array(TYPES),
                        tol_ms=np.array(TOL_MS), n_null=N_NULL)
    print(f'{len(res["uuid"])} cells -> {args.out / "seq_trial_peak.npz"}')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['compute', 'stack'])
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--clusters', type=Path, default=None)
    ap.add_argument('--trials', type=Path, default=None)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--n-shards', type=int, default=1)
    ap.add_argument('--pids', nargs='*')
    ap.add_argument('--one-cache-dir', type=Path, default=None)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    compute(args) if args.step == 'compute' else stack(args)


if __name__ == '__main__':
    sys.exit(main())
