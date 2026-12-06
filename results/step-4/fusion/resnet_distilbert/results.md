# fusion_resnet_distilbert — Step 4 results

Threshold rule `val_clean_fpr<=0.05` (single); headline: t = 0.759545 (val clean FPR 0.049).

Bootstrap: 2000 attack-cluster resamples; CIs are unadjusted 95% percentile intervals. The primary statistic is the mean of per-seed AUROCs.

## val

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.819 [0.738, 0.886] | 0.819–0.819 |
| FPR at 95% TPR | 0.782 [0.490, 0.886] | 0.782–0.782 |
| TPR at 1% FPR | 0.136 [0.064, 0.256] | 0.136–0.136 |
| Pair accuracy (ties ½) | 0.868 [0.781, 0.938] | 0.868–0.868 |
| Pair accuracy (ties wrong) | 0.868 [0.781, 0.938] | 0.868–0.868 |
| Tied pairs | 0.000 [0.000, 0.000] | 0.000–0.000 |
| TPR at t | 0.453 [0.323, 0.573] | 0.453–0.453 |
| Clean FPR at t | 0.049 [0.030, 0.070] | 0.049–0.049 |
| Precision at t | 0.903 [0.859, 0.937] | 0.903–0.903 |
| F1 at t | 0.604 [0.474, 0.706] | 0.604–0.604 |

Clean false alarms at t: 0.049 [0.030, 0.070] (benign clusters); by benign source: claude 0.043 [0.022, 0.064], gpt 0.063 [0.019, 0.112].

## test_id

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.771 [0.694, 0.846] | 0.771–0.771 |
| FPR at 95% TPR | 0.778 [0.643, 0.857] | 0.778–0.778 |
| TPR at 1% FPR | 0.086 [0.040, 0.195] | 0.086–0.086 |
| Pair accuracy (ties ½) | 0.841 [0.751, 0.923] | 0.841–0.841 |
| Pair accuracy (ties wrong) | 0.841 [0.751, 0.923] | 0.841–0.841 |
| Tied pairs | 0.000 [0.000, 0.000] | 0.000–0.000 |
| TPR at t | 0.440 [0.318, 0.563] | 0.440–0.440 |
| Clean FPR at t | 0.092 [0.066, 0.119] | 0.092–0.092 |
| Precision at t | 0.827 [0.751, 0.887] | 0.827–0.827 |
| F1 at t | 0.574 [0.450, 0.685] | 0.574–0.574 |

Clean false alarms at t: 0.092 [0.064, 0.128] (benign clusters); by benign source: claude 0.096 [0.063, 0.147], gpt 0.075 [0.037, 0.102].

## test_ood

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.463 [0.423, 0.507] | 0.463–0.463 |
| FPR at 95% TPR | 0.948 [0.930, 0.967] | 0.948–0.948 |
| TPR at 1% FPR | 0.008 [0.003, 0.017] | 0.008–0.008 |
| Pair accuracy (ties ½) | 0.467 [0.393, 0.545] | 0.467–0.467 |
| Pair accuracy (ties wrong) | 0.467 [0.393, 0.545] | 0.467–0.467 |
| Tied pairs | 0.000 [0.000, 0.000] | 0.000–0.000 |
| TPR at t | 0.512 [0.459, 0.568] | 0.512–0.512 |
| Clean FPR at t | 0.571 [0.511, 0.625] | 0.571–0.571 |
| Precision at t | 0.473 [0.442, 0.507] | 0.473–0.473 |
| F1 at t | 0.492 [0.453, 0.532] | 0.492–0.492 |

Clean false alarms at t: 0.571 [0.465, 0.674] (benign clusters); by benign source: claude 0.593 [0.477, 0.698], gpt 0.447 [0.362, 0.545].
