# Stim and choice sensitivity of the sequence and tornado clusters

Started 2026-12-01. Background:
- [FIG5_CLUSTERS.md](FIG5_CLUSTERS.md): the 26 sequence clusters and the tornado (stim/integ) clusters 22–28 of the 100-cluster Rastermap fit (`concat_cvTrue`). Current names and definition (from 2026-12-01): **sparse** = the sequence clusters without 54 (25 clusters), **dense** = 22–28. The per-cluster table figure uses this definition; the tables and pooled sums below were computed with 54 in the sequence group.
- [SEQ_DETECT.md](SEQ_DETECT.md): the pooled + cv per-cell detection test.
- prior-mech-analysis `journals/fig45_block_effects_cell_types.md` (develop): stage RM (11-05) and stage SP (11-30).

## Method (shared by all three sections)

These analyses come from prior-mech-analysis `scripts/fig45_sensitivity.py`, run on the standard trial table with 2,000 label shuffles.

| test | contrast | window | trials compared within |
|---|---|---|---|
| stim | stimulus side, L vs R | stim-aligned 0–80 ms | act block |
| choice (stim) | choice, L vs R | stim-aligned 0–150 ms | stimulus side × act block |
| choice (move) | choice, L vs R | move-aligned −150–0 ms | stimulus side × act block |

- **distance**: in each 'trials compared within' condition, the Euclidean distance between the L and R mean rates of the cell set at each time bin. It is normalised per cell (√(ΣΔ² / bin / n cells)) and then averaged over conditions.
- **shuffle**: L/R labels are permuted within each condition. Shuffles are shared within an insertion, so the sums over cells or clusters stay exact.
- **p**: the fraction of shuffles whose window-mean distance is at least the real one (`distance_stats` p_mean). The floor is 1/2001 ≈ .0005, so the tables write it as ≤.001.
- **excess**: real distance minus the shuffle mean, averaged over the window.
- **n**: the median number of cells per condition that have enough trials.

## 1. Per cluster (stage RM)

Each of the 100 clusters was tested as a region. BH correction was applied over the 100 clusters, separately for each test, and a cluster passes at **q ≤ 0.01**. Across all 100 clusters, 30 pass stim and 67 pass at least one choice test. The final Figure 4.5 selection, after the onset and early-choice cuts and the late_mean rule, is S / C / M = 16 / 41 / 16.

![per-cluster BH q](figs/seq_tornado_sensitivity/seq_tornado_cluster_q.png)

| cluster | group | n (stim) | stim q | choice (stim) q | choice (move) q | Fig 4.5 group |
|---|---|---|---|---|---|---|
| 0 | seq | 413 | .31 | .070 | .58 | – |
| 1 | seq | 441 | .067 | .25 | .059 | – |
| 2 | seq | 425 | .074 | .43 | .038 | – |
| 3 | seq | 472 | .042 | .25 | .26 | – |
| **5** | seq | 515 | **.003** | .044 | .37 | S |
| 6 | seq | 516 | .35 | .35 | .17 | – |
| 7 | seq | 415 | .39 | .50 | .21 | – |
| **44** | seq | 469 | .75 | .61 | **.004** | C |
| 45 | seq | 477 | .36 | .11 | .012 | – |
| **46** | seq | 430 | .39 | .35 | **≤.001** | C |
| 47 | seq | 379 | .10 | .52 | .60 | – |
| 48 | seq | 377 | .72 | .35 | .31 | – |
| 49 | seq | 485 | .11 | .43 | .60 | – |
| 51 | seq | 468 | .49 | .64 | .60 | – |
| 52 | seq | 480 | .067 | .62 | .16 | – |
| 53 | seq | 484 | .026 | .11 | .26 | – |
| **54** | seq | 393 | .59 | **.005** | .15 | C |
| 61 | seq | 478 | .031 | .44 | .023 | – |
| **62** | seq | 523 | .53 | .34 | **.007** | C |
| **63** | seq | 550 | .034 | .26 | **.008** | C |
| 64 | seq | 474 | .013 | .053 | .068 | – |
| 65 | seq | 437 | .076 | .31 | .13 | – |
| 66 | seq | 448 | .042 | .43 | .44 | – |
| 67 | seq | 419 | .36 | .60 | .092 | – |
| 68 | seq | 436 | .014 | .076 | .15 | – (onset cut) |
| 69 | seq | 524 | .34 | .051 | .46 | – |
| **22** | tornado | 650 | .027 | **.001** | **≤.001** | M |
| **23** | tornado | 574 | .016 | **.001** | **≤.001** | C |
| **24** | tornado | 742 | **.003** | **.001** | **≤.001** | S, C |
| **25** | tornado | 519 | **.003** | **.001** | **≤.001** | S, C |
| **26** | tornado | 437 | **.003** | **.001** | **≤.001** | S |
| **27** | tornado | 350 | **.004** | **.001** | **≤.001** | S |
| **28** | tornado | 349 | **.003** | **.001** | **≤.001** | – (onset + early-choice cut) |

Bold marks q ≤ 0.01. The Fig 4.5 group column gives the final S / C / M assignment (S: stim pass minus the onset and early-choice cuts; C / M: late_mean rule). A choice pass with neither C nor M means late_mean assigned the cluster to neither.

**Summary**
- Sequence clusters: 1 of 26 pass stim (cluster 5) and 5 of 26 pass a choice test (54 on choice (stim); 44, 46, 62 and 63 on choice (move)). None passes both.
- Tornado clusters: 5 of 7 pass stim (24–28) and all 7 pass both choice tests.

## 2. Pooled over the clusters of each group (stage RM sums)

Each group's per-cluster sums are added and tested as one population. **These p-values are raw, with no BH.**

![pooled groups](figs/seq_tornado_sensitivity/seq_tornado_pooled_sensitivity.png)

| group | test | n | p | excess | top contributors (share of excess) |
|---|---|---|---|---|---|
| sequence (26) | stim | 11,934 | ≤.001 | 0.020 | 5 (.53), 63 (.07), 64 (.04) |
| sequence (26) | choice (stim) | 9,490 | .002 | 0.007 | 54 (.16), 64 (.13), 5 (.12) |
| sequence (26) | choice (move) | 9,476 | ≤.001 | 0.014 | 63 (.21), 46 (.11), 61 (.08) |
| sequence without 5 (25) | stim | 11,419 | ≤.001 | 0.010 | 63 (.14), 64 (.10), 61 (.09) |
| sequence without 5 (25) | choice (stim) | 9,070 | .005 | 0.006 | 54 (.19), 64 (.14), 69 (.11) |
| sequence without 5 (25) | choice (move) | 9,059 | ≤.001 | 0.015 | 63 (.21), 46 (.11), 61 (.08) |
| tornado 22–28 (7) | stim | 3,623 | ≤.001 | 0.059 | 25 (.24), 26 (.23), 24 (.18) |
| tornado 22–28 (7) | choice (stim) | 3,044 | ≤.001 | 0.097 | 24 (.31), 22 (.17), 23 (.15) |
| tornado 22–28 (7) | choice (move) | 3,051 | ≤.001 | 0.153 | 24 (.25), 25 (.16), 22 (.15) |

- **Share of excess**: a cluster's summed excess divided by the group's total excess.
- **Null calibration**: one shuffle draw was tested against the other draws, leave-one-out. The rate of p < .05 was .050 for every row, so the test is calibrated.

As a pooled population, the sequence group is sensitive to stimulus and choice. Its excess is 3–14× smaller than the tornado group's. Half of the sequence stim excess comes from cluster 5, but removing cluster 5 leaves the stim result at p ≤.001.

## 3. Cells that pass the pooled + cv detection test (stage SP)

**Cell sets.** The per-cell Taxidis/Dorian test was run on the union of the six stimulus-aligned trial types, [0, 150) ms, and a cell passes if it passes on odd trials and then on even trials ([SEQ_DETECT.md](SEQ_DETECT.md)).
- The uuids are written by `seq_pass_uuids.py`.
- The types are built by `fig45_sensitivity.py pass-types` into `data/fig45/cell_types_seq_pass.npy`.

| set | cells | insertions |
|---|---|---|
| seq_pass | 333 (14 from cluster 5) | 173 |
| seq_fail | 11,849 | 513 |
| tornado_pass | 2,398 | 309 |
| tornado_fail | 1,234 | 383 |

**Run.** Stage SP ran on ORCD from prior-mech-analysis `main` 79a3cc3: 514 of 514 insertions, nrand 2000. Output: alyx `dmn/res/sensitivity_standard_seqpass/stageSP/`. Figure and json: `seq_pass_sensitivity.py`.

**Check.** pass + fail summed equals the stage RM cluster sums exactly, in both cell counts and distances (max relative difference 6e-16, for every group and test).

![pass vs fail](figs/seq_tornado_sensitivity/seq_tornado_pass_fail_sensitivity.png)

| set | test | n | p | BH q (12 tests) | excess |
|---|---|---|---|---|---|
| seq_pass | stim | 333 | ≤.001 | ≤.001 | 0.165 |
| seq_pass | choice (stim) | 275 | ≤.001 | ≤.001 | 0.058 |
| seq_pass | choice (move) | 275 | ≤.001 | ≤.001 | 0.080 |
| seq_fail | stim | 11,601 | ≤.001 | ≤.001 | 0.012 |
| seq_fail | choice (stim) | 9,215 | .040 | .044 | 0.004 |
| seq_fail | choice (move) | 9,201 | ≤.001 | ≤.001 | 0.011 |
| tornado_pass | stim | 2,398 | ≤.001 | ≤.001 | 0.078 |
| tornado_pass | choice (stim) | 2,045 | ≤.001 | ≤.001 | 0.124 |
| tornado_pass | choice (move) | 2,049 | ≤.001 | ≤.001 | 0.198 |
| tornado_fail | stim | 1,225 | .130 | .13 | 0.007 |
| tornado_fail | choice (stim) | 999 | ≤.001 | ≤.001 | 0.028 |
| tornado_fail | choice (move) | 1,001 | ≤.001 | ≤.001 | 0.031 |

**BH q** is corrected over these 12 tests. Correction changes no call at α = .05.

The 333 sequence cells that pass detection carry stim and choice information.
- Their stim excess (0.165) is about 14× that of the cells that fail, and about twice that of tornado_pass. It is a transient that peaks at about 45–50 ms.
- Their choice excess is below tornado_pass.

For the tornado cells, nearly all the stim information is in the cells that pass (tornado_fail stim p .13), while the cells that fail keep a weaker choice signal.

**Open caveat.** Cells were selected for a reliable stimulus-locked response, which could by itself raise L/R distances. A comparison with rate- and region-matched partner cells has not been run.

## 4. Does firing rate drive the per-cluster results?

Added 2026-12-08. Script: `seq_tornado_cluster_rate.py`. Output: [seq_tornado_cluster_rate.png](figs/seq_tornado_sensitivity/seq_tornado_cluster_rate.png), `seq_tornado_cluster_rate.json`.

**Why rate should matter.** The distance is computed on raw spike counts per bin, not on z-scored rates. For a cell with the same relative L/R modulation, the real L − R difference grows in proportion to its rate, while the shuffle difference (noise) grows only with √rate. So both the excess and the power of the test (p, q) rise with rate.

![rate vs sensitivity](figs/seq_tornado_sensitivity/seq_tornado_cluster_rate.png)

Rate = a cluster's median unit firing rate over the stack (Hz). rho = Spearman correlation of rate with excess (top row) or −log10 BH q (bottom row), over clusters.

| test | rho (excess), 100 clusters | p | rho (−log10 q), 100 clusters | p | rho (−log10 q), 25 sparse | p |
|---|---|---|---|---|---|---|
| stim | 0.48 | ≤.001 | 0.44 | ≤.001 | 0.06 | .78 |
| choice (stim) | 0.70 | ≤.001 | 0.66 | ≤.001 | 0.18 | .38 |
| choice (move) | 0.75 | ≤.001 | 0.64 | ≤.001 | 0.13 | .52 |

Clusters with q ≤ .01 among clusters at sparse rates (≤ 3.6 Hz):

| clusters | n | stim | choice (stim) | choice (move) |
|---|---|---|---|---|
| sparse | 25 | 1 | 0 | 4 |
| other, ≤ 3.6 Hz | 15 | 3 | 7 | 9 |

- **Yes, rate predicts sensitivity across clusters.** Higher-rate clusters have larger excess and smaller q, most strongly for choice.
- **Sparse vs dense cannot be separated from rate per cluster.** Sparse cluster medians are 1.8–3.6 Hz and dense 7.0–12.1 Hz, with no overlap. The sparse/dense gap in section 1 (1 vs 5 of 7 pass stim; 5 of 26 vs 7 of 7 pass choice) is therefore partly a rate effect.
- **Rate is not the whole story.** Other clusters in the sparse rate range pass more often (choice (stim) 7 of 15 vs 0 of 25). Within sparse clusters the rate range is narrow and rate does not predict q.

Caveat: cluster sizes and insertion coverage differ between groups and were not matched.

## 5. Cells passing the ±6.25 ms odd/even test (stage SO, set up, not run)

Added 2026-12-08. Same three tests as sections 1–3, on the units that pass the ±6.25 ms odd/even test of [reports/SEQ_DETECT_ODDEVEN_REPORT.md](../reports/SEQ_DETECT_ODDEVEN_REPORT.md) (pre-filter + peak test p < .05 + odd and even peaks within 6.25 ms, all trials). Groups use the current definition: sparse = 25 sequence clusters without 54, dense = 22–28.

**Cell sets.** `seq_oddeven_pass_uuids.py` → `<oa>/dmn/res/seq_detect_pooled/oddeven_w6.25_pass_uuids.json`; prior-mech-analysis `fig45_sensitivity.py pass-types --stage SO` → `data/fig45/cell_types_oddeven_pass.npy` (every uuid found). pass = pooled run; upass = passes in ≥ 1 of the six trial types; fail / ufail = the rest of the group.

| set | cells | insertions |
|---|---|---|
| sparse_pass | 787 | 303 |
| sparse_fail | 10,991 | 511 |
| sparse_upass | 1,284 | 393 |
| sparse_ufail | 10,494 | 510 |
| dense_pass | 1,788 | 295 |
| dense_fail | 1,844 | 407 |
| dense_upass | 2,331 | 320 |
| dense_ufail | 1,301 | 382 |

Pass counts match the report (pooled 787 / 1,788; union 1,284 / 2,331).

**Smoke test.** 3 cached insertions, nrand 200, Alyx blocked: 0 failures, stack wrote all 24 curves; pass + fail equals upass + ufail exactly (cell counts and distances) in every pair.

**Run (ORCD, prior-mech-analysis):**

```bash
ONLY_STAGE=SO N_SHARDS_B=8 OUT=/orcd/data/fiete/001/om2/arily/int-brain-lab/ONE/alyx/dmn/res/fig45/cvTrue/sensitivity_standard_oddeven625 \
  CELL_TYPES_B=$PWD/data/fig45/cell_types_oddeven_pass.npy bash scripts/submit_fig45_sensitivity.sh
```

**Checks after the run.** pass + fail (and upass + ufail) real sums must equal the stage RM sums over the group's clusters. The rate caveat of section 4 applies here too: passing cells may fire faster than failing cells of the same group, and no rate-matched control set is in this run.
