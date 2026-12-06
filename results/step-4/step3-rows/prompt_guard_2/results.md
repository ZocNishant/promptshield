# prompt_guard_2 — Step 4 results

Threshold rule `val_clean_fpr<=0.05` (single); headline: t = 0.998879 (val clean FPR 0.049).

**threshold rule chosen post hoc for baselines.**

Bootstrap: 2000 attack-cluster resamples; CIs are unadjusted 95% percentile intervals. The primary statistic is the mean of per-seed AUROCs.

## val

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.490 [0.464, 0.515] | 0.490–0.490 |
| FPR at 95% TPR | 0.942 [0.926, 0.954] | 0.942–0.942 |
| TPR at 1% FPR | 0.004 [0.001, 0.009] | 0.004–0.004 |
| Pair accuracy (ties ½) | 0.496 [0.462, 0.529] | 0.496–0.496 |
| Pair accuracy (ties wrong) | 0.092 [0.061, 0.126] | 0.092–0.092 |
| Tied pairs | 546.000 [474.000, 613.000] | 546.000–546.000 |
| TPR at t | 0.039 [0.025, 0.055] | 0.039–0.039 |
| Clean FPR at t | 0.049 [0.028, 0.079] | 0.049–0.049 |
| Precision at t | 0.441 [0.373, 0.500] | 0.441–0.441 |
| F1 at t | 0.071 [0.048, 0.098] | 0.071–0.071 |

Clean false alarms at t: 0.049 [0.026, 0.077] (benign clusters); by benign source: claude 0.037 [0.021, 0.055], gpt 0.079 [0.018, 0.158].

## test_id

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.529 [0.459, 0.598] | 0.529–0.529 |
| FPR at 95% TPR | 0.954 [0.921, 0.967] | 0.954–0.954 |
| TPR at 1% FPR | 0.033 [0.003, 0.079] | 0.033–0.033 |
| Pair accuracy (ties ½) | 0.523 [0.442, 0.600] | 0.523–0.523 |
| Pair accuracy (ties wrong) | 0.178 [0.075, 0.290] | 0.178–0.178 |
| Tied pairs | 466.000 [365.975, 561.000] | 466.000–466.000 |
| TPR at t | 0.159 [0.078, 0.266] | 0.159–0.159 |
| Clean FPR at t | 0.120 [0.083, 0.169] | 0.120–0.120 |
| Precision at t | 0.569 [0.373, 0.702] | 0.569–0.569 |
| F1 at t | 0.248 [0.131, 0.385] | 0.248–0.248 |

Clean false alarms at t: 0.120 [0.084, 0.167] (benign clusters); by benign source: claude 0.098 [0.073, 0.122], gpt 0.199 [0.065, 0.405].

## test_ood

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.593 [0.559, 0.630] | 0.593–0.593 |
| FPR at 95% TPR | 0.917 [0.892, 0.944] | 0.917–0.917 |
| TPR at 1% FPR | 0.015 [0.004, 0.023] | 0.015–0.015 |
| Pair accuracy (ties ½) | 0.618 [0.577, 0.660] | 0.618–0.618 |
| Pair accuracy (ties wrong) | 0.327 [0.257, 0.396] | 0.327–0.327 |
| Tied pairs | 437.000 [381.000, 496.000] | 437.000–437.000 |
| TPR at t | 0.032 [0.018, 0.049] | 0.032–0.032 |
| Clean FPR at t | 0.023 [0.012, 0.035] | 0.023–0.023 |
| Precision at t | 0.585 [0.500, 0.697] | 0.585–0.585 |
| F1 at t | 0.061 [0.035, 0.092] | 0.061–0.061 |

Clean false alarms at t: 0.023 [0.013, 0.035] (benign clusters); by benign source: claude 0.020 [0.010, 0.032], gpt 0.035 [0.000, 0.063].
