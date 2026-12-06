# lean_resnet50_kan — Step 4 results

Threshold rule `val_clean_fpr<=0.05` (single); headline: t = 0.868148 (val clean FPR 0.049).

Bootstrap: 2000 attack-cluster resamples; CIs are unadjusted 95% percentile intervals. The primary statistic is the mean of per-seed AUROCs.

## val

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.601 [0.540, 0.667] | 0.601–0.601 |
| FPR at 95% TPR | 0.920 [0.861, 0.960] | 0.920–0.920 |
| TPR at 1% FPR | 0.059 [0.014, 0.123] | 0.059–0.059 |
| Pair accuracy (ties ½) | 0.667 [0.584, 0.747] | 0.667–0.667 |
| Pair accuracy (ties wrong) | 0.667 [0.584, 0.747] | 0.667–0.667 |
| Tied pairs | 0.000 [0.000, 0.000] | 0.000–0.000 |
| TPR at t | 0.141 [0.072, 0.225] | 0.141–0.141 |
| Clean FPR at t | 0.049 [0.037, 0.062] | 0.049–0.049 |
| Precision at t | 0.742 [0.581, 0.835] | 0.742–0.742 |
| F1 at t | 0.237 [0.128, 0.355] | 0.237–0.237 |

Clean false alarms at t: 0.049 [0.035, 0.063] (benign clusters); by benign source: claude 0.054 [0.040, 0.068], gpt 0.037 [0.011, 0.068].
Slot selection: injected 0.436 [0.354, 0.535] vs reference 0.250; clean 0.243 [0.181, 0.307].

## test_id

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.568 [0.503, 0.632] | 0.568–0.568 |
| FPR at 95% TPR | 0.935 [0.893, 0.959] | 0.935–0.935 |
| TPR at 1% FPR | 0.015 [0.009, 0.032] | 0.015–0.015 |
| Pair accuracy (ties ½) | 0.650 [0.549, 0.741] | 0.650–0.650 |
| Pair accuracy (ties wrong) | 0.650 [0.549, 0.741] | 0.650–0.650 |
| Tied pairs | 0.000 [0.000, 0.000] | 0.000–0.000 |
| TPR at t | 0.093 [0.063, 0.131] | 0.093–0.093 |
| Clean FPR at t | 0.081 [0.048, 0.126] | 0.081–0.081 |
| Precision at t | 0.534 [0.398, 0.663] | 0.534–0.534 |
| F1 at t | 0.159 [0.110, 0.215] | 0.159–0.159 |

Clean false alarms at t: 0.081 [0.049, 0.127] (benign clusters); by benign source: claude 0.081 [0.041, 0.148], gpt 0.082 [0.051, 0.117].
Slot selection: injected 0.376 [0.293, 0.464] vs reference 0.250; clean 0.268 [0.204, 0.335].

## test_ood

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.474 [0.434, 0.514] | 0.474–0.474 |
| FPR at 95% TPR | 0.965 [0.946, 0.987] | 0.965–0.965 |
| TPR at 1% FPR | 0.009 [0.003, 0.019] | 0.009–0.009 |
| Pair accuracy (ties ½) | 0.475 [0.403, 0.550] | 0.475–0.475 |
| Pair accuracy (ties wrong) | 0.475 [0.403, 0.550] | 0.475–0.475 |
| Tied pairs | 0.000 [0.000, 0.000] | 0.000–0.000 |
| TPR at t | 0.173 [0.142, 0.206] | 0.173–0.173 |
| Clean FPR at t | 0.212 [0.175, 0.250] | 0.212–0.212 |
| Precision at t | 0.450 [0.395, 0.506] | 0.450–0.450 |
| F1 at t | 0.250 [0.210, 0.289] | 0.250–0.250 |

Clean false alarms at t: 0.212 [0.164, 0.263] (benign clusters); by benign source: claude 0.225 [0.173, 0.286], gpt 0.140 [0.077, 0.213].
Slot selection: injected 0.249 [0.192, 0.310] vs reference 0.250; clean 0.275 [0.224, 0.332].
