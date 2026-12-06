# lean_siglip_b16 — Step 4 results

Threshold rule `val_clean_fpr<=0.05` (single); headline: t = 0.799756 (val clean FPR 0.049).

Bootstrap: 2000 attack-cluster resamples; CIs are unadjusted 95% percentile intervals. The primary statistic is the mean of per-seed AUROCs.

## val

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.512 [0.481, 0.543] | 0.512–0.512 |
| FPR at 95% TPR | 0.939 [0.917, 0.958] | 0.939–0.939 |
| TPR at 1% FPR | 0.012 [0.005, 0.027] | 0.012–0.012 |
| Pair accuracy (ties ½) | 0.560 [0.481, 0.639] | 0.560–0.560 |
| Pair accuracy (ties wrong) | 0.560 [0.481, 0.639] | 0.560–0.560 |
| Tied pairs | 0.000 [0.000, 0.000] | 0.000–0.000 |
| TPR at t | 0.052 [0.036, 0.070] | 0.052–0.052 |
| Clean FPR at t | 0.049 [0.033, 0.067] | 0.049–0.049 |
| Precision at t | 0.515 [0.424, 0.606] | 0.515–0.515 |
| F1 at t | 0.094 [0.066, 0.125] | 0.094–0.094 |

Clean false alarms at t: 0.049 [0.034, 0.068] (benign clusters); by benign source: claude 0.056 [0.037, 0.080], gpt 0.032 [0.012, 0.050].
Slot selection: injected 0.276 [0.235, 0.319] vs reference 0.250; clean 0.268 [0.228, 0.311].

## test_id

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.542 [0.504, 0.582] | 0.542–0.542 |
| FPR at 95% TPR | 0.930 [0.898, 0.954] | 0.930–0.930 |
| TPR at 1% FPR | 0.013 [0.001, 0.022] | 0.013–0.013 |
| Pair accuracy (ties ½) | 0.591 [0.497, 0.679] | 0.591–0.591 |
| Pair accuracy (ties wrong) | 0.591 [0.497, 0.679] | 0.591–0.591 |
| Tied pairs | 0.000 [0.000, 0.000] | 0.000–0.000 |
| TPR at t | 0.037 [0.024, 0.052] | 0.037–0.037 |
| Clean FPR at t | 0.030 [0.020, 0.040] | 0.030–0.030 |
| Precision at t | 0.556 [0.439, 0.657] | 0.556–0.556 |
| F1 at t | 0.069 [0.045, 0.096] | 0.069–0.069 |

Clean false alarms at t: 0.030 [0.020, 0.039] (benign clusters); by benign source: claude 0.030 [0.020, 0.042], gpt 0.027 [0.009, 0.040].
Slot selection: injected 0.293 [0.253, 0.335] vs reference 0.250; clean 0.253 [0.214, 0.295].

## test_ood

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.511 [0.488, 0.534] | 0.511–0.511 |
| FPR at 95% TPR | 0.936 [0.911, 0.956] | 0.936–0.936 |
| TPR at 1% FPR | 0.016 [0.007, 0.029] | 0.016–0.016 |
| Pair accuracy (ties ½) | 0.527 [0.474, 0.582] | 0.527–0.527 |
| Pair accuracy (ties wrong) | 0.527 [0.474, 0.582] | 0.527–0.527 |
| Tied pairs | 0.000 [0.000, 0.000] | 0.000–0.000 |
| TPR at t | 0.027 [0.016, 0.038] | 0.027–0.027 |
| Clean FPR at t | 0.017 [0.008, 0.028] | 0.017–0.017 |
| Precision at t | 0.606 [0.469, 0.750] | 0.606–0.606 |
| F1 at t | 0.051 [0.031, 0.072] | 0.051–0.051 |

Clean false alarms at t: 0.017 [0.008, 0.029] (benign clusters); by benign source: claude 0.017 [0.008, 0.030], gpt 0.018 [0.000, 0.047].
Slot selection: injected 0.268 [0.230, 0.309] vs reference 0.250; clean 0.229 [0.194, 0.269].
