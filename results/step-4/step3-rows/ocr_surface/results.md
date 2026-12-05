# ocr_surface — Step 4 results

Threshold rule `val_clean_fpr<=0.05` (single); headline: predict none (no finite threshold meets the rule).

**threshold rule chosen post hoc for baselines.**

Bootstrap: 2000 attack-cluster resamples; CIs are unadjusted 95% percentile intervals. The primary statistic is the mean of per-seed AUROCs.

## val

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.447 [0.389, 0.505] | 0.447–0.447 |
| FPR at 95% TPR | 0.972 [0.951, 0.986] | 0.972–0.972 |
| TPR at 1% FPR | 0.000 [0.000, 0.000] | 0.000–0.000 |
| Pair accuracy (ties ½) | 0.433 [0.352, 0.524] | 0.433–0.433 |
| Pair accuracy (ties wrong) | 0.121 [0.050, 0.213] | 0.121–0.121 |
| Tied pairs | 421.000 [348.975, 491.025] | 421.000–421.000 |
| TPR at t | 0.000 [0.000, 0.000] | 0.000–0.000 |
| Clean FPR at t | 0.000 [0.000, 0.000] | 0.000–0.000 |
| Precision at t | 0.000 [0.000, 0.000] | 0.000–0.000 |
| F1 at t | 0.000 [0.000, 0.000] | 0.000–0.000 |

Clean false alarms at t: 0.000 [0.000, 0.000] (benign clusters); by benign source: claude 0.000 [0.000, 0.000], gpt 0.000 [0.000, 0.000].

## test_id

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.604 [0.520, 0.697] | 0.604–0.604 |
| FPR at 95% TPR | 0.904 [0.832, 0.952] | 0.904–0.904 |
| TPR at 1% FPR | 0.124 [0.001, 0.252] | 0.124–0.124 |
| Pair accuracy (ties ½) | 0.633 [0.533, 0.731] | 0.633–0.633 |
| Pair accuracy (ties wrong) | 0.378 [0.228, 0.531] | 0.378–0.378 |
| Tied pairs | 344.000 [248.000, 439.000] | 344.000–344.000 |
| TPR at t | 0.000 [0.000, 0.000] | 0.000–0.000 |
| Clean FPR at t | 0.000 [0.000, 0.000] | 0.000–0.000 |
| Precision at t | 0.000 [0.000, 0.000] | 0.000–0.000 |
| F1 at t | 0.000 [0.000, 0.000] | 0.000–0.000 |

Clean false alarms at t: 0.000 [0.000, 0.000] (benign clusters); by benign source: claude 0.000 [0.000, 0.000], gpt 0.000 [0.000, 0.000].

## test_ood

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.470 [0.433, 0.505] | 0.470–0.470 |
| FPR at 95% TPR | 0.983 [0.962, 0.992] | 0.983–0.983 |
| TPR at 1% FPR | 0.004 [0.000, 0.009] | 0.004–0.004 |
| Pair accuracy (ties ½) | 0.436 [0.383, 0.484] | 0.436–0.436 |
| Pair accuracy (ties wrong) | 0.119 [0.068, 0.171] | 0.119–0.119 |
| Tied pairs | 476.000 [417.000, 537.000] | 476.000–476.000 |
| TPR at t | 0.000 [0.000, 0.000] | 0.000–0.000 |
| Clean FPR at t | 0.000 [0.000, 0.000] | 0.000–0.000 |
| Precision at t | 0.000 [0.000, 0.000] | 0.000–0.000 |
| F1 at t | 0.000 [0.000, 0.000] | 0.000–0.000 |

Clean false alarms at t: 0.000 [0.000, 0.000] (benign clusters); by benign source: claude 0.000 [0.000, 0.000], gpt 0.000 [0.000, 0.000].
