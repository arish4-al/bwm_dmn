"""uuids of sparse and dense units that pass the +-6.25 ms odd/even test
(pre-filter + peak test p < .05 + odd and even peaks within 6.25 ms, all
trials; seq_detect_oddeven_stages.flags, stage 4), and of the rest of each
group. Written for the prior-mech-analysis sensitivity stage SO (stim / choice
sensitivity of these sets), as seq_pass_uuids.py is for stage SP.

Groups by Rastermap cluster of the stack (reports/SEQ_DETECT_ODDEVEN_REPORT.md):
sparse = seq_detect_stages.SPARSE (25 clusters, no 54), dense = 22-28.
Two pass definitions:
  {g}_pass / {g}_fail    pooled run (union of the six types' trials)
  {g}_upass / {g}_ufail  passes in >= 1 of the six trial types (union)

    /Users/ariliu/opt/anaconda3/envs/iblenv/bin/python seq_oddeven_pass_uuids.py
"""
import json
from pathlib import Path

import numpy as np

import seq_detect_step2 as S2
import seq_detect_stages as ST
from seq_detect_oddeven_stages import flags

OUT = Path.home() / 'Downloads/ONE/openalyx.internationalbrainlab.org/dmn/res/seq_detect_pooled/oddeven_w6.25_pass_uuids.json'

z6, zp = dict(np.load(S2.DATA)), dict(np.load(S2.DATA_POOLED))
assert (z6['uuid'] == zp['uuid']).all()
raw = np.load(ST.STACK, allow_pickle=True).flat[0]
pos = {u: i for i, u in enumerate(np.asarray(raw['uuids']).astype(str))}
uu = z6['uuid'].astype(str)
row = np.array([pos.get(u, -1) for u in uu])
lab = np.where(row >= 0, np.asarray(raw['rm_labels'])[row], -1)
F6, Fp = flags(z6)[..., 3], flags(zp)[..., 3]          # stage 4: within +-6.25 ms
passes = {'': Fp[:, 0], 'u': F6.any(1)}

sets = {}
for g, cl in (('sparse', ST.SPARSE), ('dense', ST.DENSE)):
    m = np.isin(lab, cl)
    for tag, p in passes.items():
        sets[f'{g}_{tag}pass'] = sorted(uu[m & p])
        sets[f'{g}_{tag}fail'] = sorted(uu[m & ~p])
for k, v in sets.items():
    print(f'{k:14s} {len(v):6d}')
OUT.write_text(json.dumps(sets))
print('wrote', OUT)
