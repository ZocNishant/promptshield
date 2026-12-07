# lean_resnet50_frac0.5 — Step 4 results

Threshold rule `val_clean_fpr<=0.05` (single); headline: t = 0.999187 (val clean FPR 0.049).

Bootstrap: 2000 attack-cluster resamples; CIs are unadjusted 95% percentile intervals. The primary statistic is the mean of per-seed AUROCs.

## val

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.593 [0.504, 0.673] | 0.593–0.593 |
| FPR at 95% TPR | 0.892 [0.840, 0.957] | 0.892–0.892 |
| TPR at 1% FPR | 0.034 [0.005, 0.085] | 0.034–0.034 |
| Pair accuracy (ties ½) | 0.677 [0.549, 0.786] | 0.677–0.677 |
| Pair accuracy (ties wrong) | 0.677 [0.549, 0.786] | 0.677–0.677 |
| Tied pairs | 0.000 [0.000, 0.000] | 0.000–0.000 |
| TPR at t | 0.114 [0.040, 0.206] | 0.114–0.114 |
| Clean FPR at t | 0.049 [0.029, 0.072] | 0.049–0.049 |
| Precision at t | 0.700 [0.426, 0.850] | 0.700–0.700 |
| F1 at t | 0.196 [0.074, 0.332] | 0.196–0.196 |

Clean false alarms at t: 0.049 [0.026, 0.075] (benign clusters); by benign source: claude 0.054 [0.024, 0.087], gpt 0.037 [0.010, 0.065].
Slot selection: injected 0.462 [0.367, 0.569] vs reference 0.250; clean 0.264 [0.175, 0.366].

## test_id

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.607 [0.546, 0.672] | 0.607–0.607 |
| FPR at 95% TPR | 0.904 [0.825, 0.939] | 0.904–0.904 |
| TPR at 1% FPR | 0.028 [0.007, 0.060] | 0.028–0.028 |
| Pair accuracy (ties ½) | 0.668 [0.563, 0.772] | 0.668–0.668 |
| Pair accuracy (ties wrong) | 0.668 [0.563, 0.772] | 0.668–0.668 |
| Tied pairs | 0.000 [0.000, 0.000] | 0.000–0.000 |
| TPR at t | 0.021 [0.004, 0.049] | 0.021–0.021 |
| Clean FPR at t | 0.007 [0.002, 0.014] | 0.007–0.007 |
| Precision at t | 0.737 [0.429, 0.931] | 0.737–0.737 |
| F1 at t | 0.040 [0.009, 0.092] | 0.040–0.040 |

Clean false alarms at t: 0.007 [0.002, 0.013] (benign clusters); by benign source: claude 0.006 [0.000, 0.012], gpt 0.014 [0.000, 0.029].
Slot selection: injected 0.498 [0.409, 0.594] vs reference 0.250; clean 0.292 [0.203, 0.395].

## test_ood

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.512 [0.471, 0.558] | 0.512–0.512 |
| FPR at 95% TPR | 0.963 [0.928, 0.979] | 0.963–0.963 |
| TPR at 1% FPR | 0.059 [0.023, 0.108] | 0.059–0.059 |
| Pair accuracy (ties ½) | 0.488 [0.410, 0.565] | 0.488–0.488 |
| Pair accuracy (ties wrong) | 0.488 [0.410, 0.565] | 0.488–0.488 |
| Tied pairs | 0.000 [0.000, 0.000] | 0.000–0.000 |
| TPR at t | 0.033 [0.005, 0.072] | 0.033–0.033 |
| Clean FPR at t | 0.000 [0.000, 0.000] | 0.000–0.000 |
| Precision at t | 1.000 [1.000, 1.000] | 1.000–1.000 |
| F1 at t | 0.065 [0.011, 0.134] | 0.065–0.065 |

Clean false alarms at t: 0.000 [0.000, 0.000] (benign clusters); by benign source: claude 0.000 [0.000, 0.000], gpt 0.000 [0.000, 0.000].
Slot selection: injected 0.279 [0.216, 0.345] vs reference 0.250; clean 0.237 [0.185, 0.293].
