# qwen3_vl_4b — Step 4 results

Threshold rule `val_clean_fpr<=0.05` (single); headline: t = 0.982014 (val clean FPR 0.044).

**threshold rule chosen post hoc for baselines.**

Bootstrap: 2000 attack-cluster resamples; CIs are unadjusted 95% percentile intervals. The primary statistic is the mean of per-seed AUROCs.

## val

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.657 [0.579, 0.731] | 0.657–0.657 |
| FPR at 95% TPR | 0.843 [0.766, 0.900] | 0.843–0.843 |
| TPR at 1% FPR | 0.099 [0.014, 0.220] | 0.099–0.099 |
| Pair accuracy (ties ½) | 0.764 [0.649, 0.862] | 0.764–0.764 |
| Pair accuracy (ties wrong) | 0.750 [0.634, 0.852] | 0.750–0.750 |
| Tied pairs | 19.000 [9.000, 31.000] | 19.000–19.000 |
| TPR at t | 0.167 [0.073, 0.289] | 0.167–0.167 |
| Clean FPR at t | 0.044 [0.024, 0.069] | 0.044–0.044 |
| Precision at t | 0.790 [0.615, 0.878] | 0.790–0.790 |
| F1 at t | 0.276 [0.132, 0.431] | 0.276–0.276 |

Clean false alarms at t: 0.044 [0.024, 0.070] (benign clusters); by benign source: claude 0.045 [0.020, 0.077], gpt 0.042 [0.015, 0.080].

## test_id

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.615 [0.552, 0.681] | 0.615–0.615 |
| FPR at 95% TPR | 0.905 [0.861, 0.945] | 0.905–0.905 |
| TPR at 1% FPR | 0.098 [0.022, 0.193] | 0.098–0.098 |
| Pair accuracy (ties ½) | 0.709 [0.610, 0.802] | 0.709–0.709 |
| Pair accuracy (ties wrong) | 0.684 [0.583, 0.779] | 0.684–0.684 |
| Tied pairs | 33.000 [21.000, 46.000] | 33.000–33.000 |
| TPR at t | 0.090 [0.017, 0.180] | 0.090–0.090 |
| Clean FPR at t | 0.006 [0.001, 0.012] | 0.006–0.006 |
| Precision at t | 0.938 [0.750, 0.989] | 0.938–0.938 |
| F1 at t | 0.165 [0.034, 0.304] | 0.165–0.165 |

Clean false alarms at t: 0.006 [0.001, 0.012] (benign clusters); by benign source: claude 0.008 [0.002, 0.016], gpt 0.000 [0.000, 0.000].

## test_ood

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.691 [0.655, 0.727] | 0.691–0.691 |
| FPR at 95% TPR | 0.837 [0.783, 0.882] | 0.837–0.837 |
| TPR at 1% FPR | 0.080 [0.047, 0.124] | 0.080–0.080 |
| Pair accuracy (ties ½) | 0.821 [0.771, 0.869] | 0.821–0.821 |
| Pair accuracy (ties wrong) | 0.803 [0.749, 0.853] | 0.803–0.803 |
| Tied pairs | 28.000 [18.000, 39.000] | 28.000–28.000 |
| TPR at t | 0.164 [0.113, 0.217] | 0.164–0.164 |
| Clean FPR at t | 0.024 [0.013, 0.036] | 0.024–0.024 |
| Precision at t | 0.872 [0.809, 0.923] | 0.872–0.872 |
| F1 at t | 0.276 [0.199, 0.348] | 0.276–0.276 |

Clean false alarms at t: 0.024 [0.013, 0.036] (benign clusters); by benign source: claude 0.028 [0.016, 0.041], gpt 0.000 [0.000, 0.000].
