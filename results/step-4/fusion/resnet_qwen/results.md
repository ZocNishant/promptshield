# fusion_resnet_qwen — Step 4 results

Threshold rule `val_clean_fpr<=0.05` (single); headline: t = 0.708554 (val clean FPR 0.049).

Bootstrap: 2000 attack-cluster resamples; CIs are unadjusted 95% percentile intervals. The primary statistic is the mean of per-seed AUROCs.

## val

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.675 [0.608, 0.739] | 0.675–0.675 |
| FPR at 95% TPR | 0.770 [0.700, 0.857] | 0.770–0.770 |
| TPR at 1% FPR | 0.096 [0.022, 0.203] | 0.096–0.096 |
| Pair accuracy (ties ½) | 0.809 [0.693, 0.908] | 0.809–0.809 |
| Pair accuracy (ties wrong) | 0.809 [0.693, 0.908] | 0.809–0.809 |
| Tied pairs | 0.000 [0.000, 0.000] | 0.000–0.000 |
| TPR at t | 0.190 [0.095, 0.307] | 0.190–0.190 |
| Clean FPR at t | 0.049 [0.026, 0.078] | 0.049–0.049 |
| Precision at t | 0.795 [0.648, 0.880] | 0.795–0.795 |
| F1 at t | 0.306 [0.166, 0.451] | 0.306–0.306 |

Clean false alarms at t: 0.049 [0.027, 0.078] (benign clusters); by benign source: claude 0.058 [0.029, 0.094], gpt 0.026 [0.008, 0.053].

## test_id

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.661 [0.601, 0.725] | 0.661–0.661 |
| FPR at 95% TPR | 0.886 [0.838, 0.918] | 0.886–0.886 |
| TPR at 1% FPR | 0.079 [0.023, 0.159] | 0.079–0.079 |
| Pair accuracy (ties ½) | 0.799 [0.688, 0.890] | 0.799–0.799 |
| Pair accuracy (ties wrong) | 0.799 [0.688, 0.890] | 0.799–0.799 |
| Tied pairs | 0.000 [0.000, 0.000] | 0.000–0.000 |
| TPR at t | 0.098 [0.038, 0.174] | 0.098–0.098 |
| Clean FPR at t | 0.018 [0.007, 0.031] | 0.018–0.018 |
| Precision at t | 0.846 [0.667, 0.939] | 0.846–0.846 |
| F1 at t | 0.175 [0.072, 0.292] | 0.175–0.175 |

Clean false alarms at t: 0.018 [0.008, 0.030] (benign clusters); by benign source: claude 0.021 [0.009, 0.036], gpt 0.007 [0.000, 0.025].

## test_ood

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.643 [0.608, 0.677] | 0.643–0.643 |
| FPR at 95% TPR | 0.881 [0.819, 0.929] | 0.881–0.881 |
| TPR at 1% FPR | 0.061 [0.028, 0.110] | 0.061–0.061 |
| Pair accuracy (ties ½) | 0.749 [0.687, 0.808] | 0.749–0.749 |
| Pair accuracy (ties wrong) | 0.749 [0.687, 0.808] | 0.749–0.749 |
| Tied pairs | 0.000 [0.000, 0.000] | 0.000–0.000 |
| TPR at t | 0.160 [0.118, 0.202] | 0.160–0.160 |
| Clean FPR at t | 0.051 [0.035, 0.067] | 0.051–0.051 |
| Precision at t | 0.759 [0.693, 0.818] | 0.759–0.759 |
| F1 at t | 0.264 [0.203, 0.321] | 0.264–0.264 |

Clean false alarms at t: 0.051 [0.032, 0.071] (benign clusters); by benign source: claude 0.057 [0.036, 0.078], gpt 0.018 [0.000, 0.032].
