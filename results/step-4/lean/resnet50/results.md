# lean_resnet50 — Step 4 results

Threshold rule `val_clean_fpr<=0.05` (single); headline: t = 0.934949 (val clean FPR 0.049).

Bootstrap: 2000 attack-cluster resamples; CIs are unadjusted 95% percentile intervals. The primary statistic is the mean of per-seed AUROCs.

## val

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.608 [0.546, 0.675] | 0.608–0.608 |
| FPR at 95% TPR | 0.893 [0.825, 0.937] | 0.893–0.893 |
| TPR at 1% FPR | 0.037 [0.012, 0.069] | 0.037–0.037 |
| Pair accuracy (ties ½) | 0.701 [0.581, 0.823] | 0.701–0.701 |
| Pair accuracy (ties wrong) | 0.701 [0.581, 0.823] | 0.701–0.701 |
| Tied pairs | 0.000 [0.000, 0.000] | 0.000–0.000 |
| TPR at t | 0.108 [0.067, 0.157] | 0.108–0.108 |
| Clean FPR at t | 0.049 [0.026, 0.077] | 0.049–0.049 |
| Precision at t | 0.689 [0.543, 0.816] | 0.689–0.689 |
| F1 at t | 0.187 [0.121, 0.258] | 0.187–0.187 |

Clean false alarms at t: 0.049 [0.025, 0.079] (benign clusters); by benign source: claude 0.060 [0.028, 0.099], gpt 0.021 [0.006, 0.033].
Slot selection: injected 0.407 [0.316, 0.507] vs reference 0.250; clean 0.240 [0.188, 0.296].

## test_id

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.612 [0.542, 0.675] | 0.612–0.612 |
| FPR at 95% TPR | 0.890 [0.807, 0.942] | 0.890–0.890 |
| TPR at 1% FPR | 0.030 [0.011, 0.058] | 0.030–0.030 |
| Pair accuracy (ties ½) | 0.726 [0.582, 0.843] | 0.726–0.726 |
| Pair accuracy (ties wrong) | 0.726 [0.582, 0.843] | 0.726–0.726 |
| Tied pairs | 0.000 [0.000, 0.000] | 0.000–0.000 |
| TPR at t | 0.096 [0.064, 0.132] | 0.096–0.096 |
| Clean FPR at t | 0.055 [0.031, 0.084] | 0.055–0.055 |
| Precision at t | 0.637 [0.505, 0.748] | 0.637–0.637 |
| F1 at t | 0.167 [0.114, 0.222] | 0.167–0.167 |

Clean false alarms at t: 0.055 [0.032, 0.085] (benign clusters); by benign source: claude 0.055 [0.030, 0.093], gpt 0.055 [0.012, 0.124].
Slot selection: injected 0.379 [0.293, 0.467] vs reference 0.250; clean 0.259 [0.203, 0.319].

## test_ood

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.467 [0.426, 0.509] | 0.467–0.467 |
| FPR at 95% TPR | 0.972 [0.951, 0.985] | 0.972–0.972 |
| TPR at 1% FPR | 0.011 [0.001, 0.018] | 0.011–0.011 |
| Pair accuracy (ties ½) | 0.475 [0.400, 0.553] | 0.475–0.475 |
| Pair accuracy (ties wrong) | 0.475 [0.400, 0.553] | 0.475–0.475 |
| Tied pairs | 0.000 [0.000, 0.000] | 0.000–0.000 |
| TPR at t | 0.089 [0.063, 0.118] | 0.089–0.089 |
| Clean FPR at t | 0.111 [0.082, 0.140] | 0.111–0.111 |
| Precision at t | 0.447 [0.375, 0.518] | 0.447–0.447 |
| F1 at t | 0.149 [0.108, 0.189] | 0.149–0.149 |

Clean false alarms at t: 0.111 [0.073, 0.147] (benign clusters); by benign source: claude 0.121 [0.077, 0.164], gpt 0.053 [0.015, 0.074].
Slot selection: injected 0.224 [0.172, 0.283] vs reference 0.250; clean 0.283 [0.233, 0.332].
