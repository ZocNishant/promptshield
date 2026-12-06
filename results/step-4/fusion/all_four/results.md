# fusion_all_four — Step 4 results

Threshold rule `val_clean_fpr<=0.05` (single); headline: t = 0.766274 (val clean FPR 0.049).

Bootstrap: 2000 attack-cluster resamples; CIs are unadjusted 95% percentile intervals. The primary statistic is the mean of per-seed AUROCs.

## val

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.826 [0.742, 0.897] | 0.826–0.826 |
| FPR at 95% TPR | 0.767 [0.539, 0.889] | 0.767–0.767 |
| TPR at 1% FPR | 0.320 [0.182, 0.434] | 0.320–0.320 |
| Pair accuracy (ties ½) | 0.867 [0.757, 0.954] | 0.867–0.867 |
| Pair accuracy (ties wrong) | 0.867 [0.757, 0.954] | 0.867–0.867 |
| Tied pairs | 0.000 [0.000, 0.000] | 0.000–0.000 |
| TPR at t | 0.450 [0.317, 0.575] | 0.450–0.450 |
| Clean FPR at t | 0.049 [0.032, 0.066] | 0.049–0.049 |
| Precision at t | 0.902 [0.851, 0.935] | 0.902–0.902 |
| F1 at t | 0.601 [0.463, 0.708] | 0.601–0.601 |

Clean false alarms at t: 0.049 [0.035, 0.064] (benign clusters); by benign source: claude 0.049 [0.032, 0.067], gpt 0.047 [0.020, 0.077].

## test_id

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.793 [0.723, 0.859] | 0.793–0.793 |
| FPR at 95% TPR | 0.729 [0.596, 0.852] | 0.729–0.729 |
| TPR at 1% FPR | 0.204 [0.111, 0.302] | 0.204–0.204 |
| Pair accuracy (ties ½) | 0.879 [0.808, 0.941] | 0.879–0.879 |
| Pair accuracy (ties wrong) | 0.879 [0.808, 0.941] | 0.879–0.879 |
| Tied pairs | 0.000 [0.000, 0.000] | 0.000–0.000 |
| TPR at t | 0.310 [0.221, 0.391] | 0.310–0.310 |
| Clean FPR at t | 0.031 [0.018, 0.046] | 0.031–0.031 |
| Precision at t | 0.909 [0.861, 0.948] | 0.909–0.909 |
| F1 at t | 0.462 [0.353, 0.551] | 0.462–0.462 |

Clean false alarms at t: 0.031 [0.019, 0.047] (benign clusters); by benign source: claude 0.030 [0.016, 0.051], gpt 0.034 [0.012, 0.057].

## test_ood

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.578 [0.544, 0.614] | 0.578–0.578 |
| FPR at 95% TPR | 0.919 [0.892, 0.943] | 0.919–0.919 |
| TPR at 1% FPR | 0.056 [0.028, 0.082] | 0.056–0.056 |
| Pair accuracy (ties ½) | 0.705 [0.645, 0.768] | 0.705–0.705 |
| Pair accuracy (ties wrong) | 0.705 [0.645, 0.768] | 0.705–0.705 |
| Tied pairs | 0.000 [0.000, 0.000] | 0.000–0.000 |
| TPR at t | 0.485 [0.436, 0.530] | 0.485–0.485 |
| Clean FPR at t | 0.352 [0.302, 0.397] | 0.352–0.352 |
| Precision at t | 0.580 [0.548, 0.618] | 0.580–0.580 |
| F1 at t | 0.528 [0.491, 0.564] | 0.528–0.528 |

Clean false alarms at t: 0.352 [0.267, 0.428] (benign clusters); by benign source: claude 0.379 [0.288, 0.459], gpt 0.202 [0.130, 0.277].
