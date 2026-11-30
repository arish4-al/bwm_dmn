"""uuids of sequence and stim/integ (tornado) units that pass the pooled + cv
test (stimulus-aligned, [0, 150) ms; journals/SEQ_DETECT.md "Pooled trial
types"), and of the ones that do not. Written for the prior-mech-analysis
sensitivity stage SP (stim / choice sensitivity of these sets).

    /Users/ariliu/opt/anaconda3/envs/iblenv/bin/python seq_pass_uuids.py
"""
import json
from pathlib import Path

import numpy as np

import seq_detect_step2 as S2

OUT = Path.home() / 'Downloads/ONE/openalyx.internationalbrainlab.org/dmn/res/seq_detect_pooled/pass_uuids.json'

S2.use_pooled()
z, groups, _ = S2.load()
O = S2.criteria(z)['odd']
uu = z['uuid'].astype(str)
sets = {}
for g, name in (('sequence', 'seq'), ('stim/integ', 'tornado')):
    idx = groups[g]
    cv = O['cv'][idx]
    sets[f'{name}_pass'] = sorted(uu[idx[cv]])
    sets[f'{name}_fail'] = sorted(uu[idx[~cv]])
for k, v in sets.items():
    print(k, len(v))
OUT.write_text(json.dumps(sets))
print('wrote', OUT)
