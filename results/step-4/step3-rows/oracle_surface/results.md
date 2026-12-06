# oracle_surface — Step 4 results

Threshold rule `val_clean_fpr<=0.05` (single); headline: t = 0.856198 (val clean FPR 0.043).

**threshold rule chosen post hoc for baselines.**

Bootstrap: 2000 attack-cluster resamples; CIs are unadjusted 95% percentile intervals. The primary statistic is the mean of per-seed AUROCs.

## val

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.486 [0.334, 0.657] | 0.486–0.486 |
| FPR at 95% TPR | 0.750 [0.583, 0.932] | 0.750–0.750 |
| TPR at 1% FPR | 0.000 [0.000, 0.000] | 0.000–0.000 |
| Pair accuracy (ties ½) | 0.461 [0.284, 0.646] | 0.461–0.461 |
| Pair accuracy (ties wrong) | 0.437 [0.257, 0.628] | 0.437–0.437 |
| Tied pairs | 33.000 [0.000, 99.000] | 33.000–33.000 |
| TPR at t | 0.000 [0.000, 0.000] | 0.000–0.000 |
| Clean FPR at t | 0.043 [0.000, 0.134] | 0.043–0.043 |
| Precision at t | 0.000 [0.000, 0.000] | 0.000–0.000 |
| F1 at t | 0.000 [0.000, 0.000] | 0.000–0.000 |

Clean false alarms at t: 0.043 [0.000, 0.137] (benign clusters); by benign source: claude 0.060 [0.000, 0.193], gpt 0.000 [0.000, 0.000].

## test_id

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.700 [0.550, 0.835] | 0.700–0.700 |
| FPR at 95% TPR | 0.548 [0.370, 0.802] | 0.548–0.548 |
| TPR at 1% FPR | 0.037 [0.000, 0.243] | 0.037–0.037 |
| Pair accuracy (ties ½) | 0.673 [0.509, 0.833] | 0.673–0.673 |
| Pair accuracy (ties wrong) | 0.627 [0.448, 0.810] | 0.627–0.627 |
| Tied pairs | 63.000 [0.000, 161.000] | 63.000–63.000 |
| TPR at t | 0.000 [0.000, 0.000] | 0.000–0.000 |
| Clean FPR at t | 0.000 [0.000, 0.000] | 0.000–0.000 |
| Precision at t | 0.000 [0.000, 0.000] | 0.000–0.000 |
| F1 at t | 0.000 [0.000, 0.000] | 0.000–0.000 |

Clean false alarms at t: 0.000 [0.000, 0.000] (benign clusters); by benign source: claude 0.000 [0.000, 0.000], gpt 0.000 [0.000, 0.000].

## test_ood

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.341 [0.263, 0.418] | 0.341–0.341 |
| FPR at 95% TPR | 0.983 [0.962, 1.000] | 0.983–0.983 |
| TPR at 1% FPR | 0.000 [0.000, 0.012] | 0.000–0.000 |
| Pair accuracy (ties ½) | 0.340 [0.244, 0.437] | 0.340–0.340 |
| Pair accuracy (ties wrong) | 0.332 [0.238, 0.429] | 0.332–0.332 |
| Tied pairs | 12.000 [0.000, 36.000] | 12.000–12.000 |
| TPR at t | 0.085 [0.025, 0.154] | 0.085–0.085 |
| Clean FPR at t | 0.113 [0.046, 0.197] | 0.113–0.113 |
| Precision at t | 0.430 [0.175, 0.690] | 0.430–0.430 |
| F1 at t | 0.142 [0.043, 0.244] | 0.142–0.142 |

Clean false alarms at t: 0.113 [0.000, 0.275] (benign clusters); by benign source: claude 0.102 [0.000, 0.298], gpt 0.175 [0.000, 0.496].
