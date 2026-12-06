# lean_resnet50_mlp — Step 4 results

Threshold rule `val_clean_fpr<=0.05` (single); headline: t = 0.500033 (val clean FPR 0.049).

Bootstrap: 2000 attack-cluster resamples; CIs are unadjusted 95% percentile intervals. The primary statistic is the mean of per-seed AUROCs.

## val

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.573 [0.536, 0.612] | 0.573–0.573 |
| FPR at 95% TPR | 0.921 [0.892, 0.945] | 0.921–0.921 |
| TPR at 1% FPR | 0.025 [0.013, 0.041] | 0.025–0.025 |
| Pair accuracy (ties ½) | 0.660 [0.576, 0.734] | 0.660–0.660 |
| Pair accuracy (ties wrong) | 0.659 [0.576, 0.732] | 0.659–0.659 |
| Tied pairs | 1.000 [0.000, 3.000] | 1.000–1.000 |
| TPR at t | 0.076 [0.050, 0.103] | 0.076–0.076 |
| Clean FPR at t | 0.049 [0.033, 0.068] | 0.049–0.049 |
| Precision at t | 0.607 [0.514, 0.693] | 0.607–0.607 |
| F1 at t | 0.134 [0.092, 0.176] | 0.134–0.134 |

Clean false alarms at t: 0.049 [0.034, 0.066] (benign clusters); by benign source: claude 0.043 [0.032, 0.055], gpt 0.063 [0.021, 0.109].
Slot selection: injected 0.427 [0.322, 0.541] vs reference 0.250; clean 0.246 [0.161, 0.342].

## test_id

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.563 [0.528, 0.602] | 0.563–0.563 |
| FPR at 95% TPR | 0.923 [0.885, 0.953] | 0.923–0.923 |
| TPR at 1% FPR | 0.018 [0.003, 0.027] | 0.018–0.018 |
| Pair accuracy (ties ½) | 0.651 [0.568, 0.733] | 0.651–0.651 |
| Pair accuracy (ties wrong) | 0.650 [0.567, 0.733] | 0.650–0.650 |
| Tied pairs | 1.000 [0.000, 3.000] | 1.000–1.000 |
| TPR at t | 0.047 [0.032, 0.064] | 0.047–0.047 |
| Clean FPR at t | 0.037 [0.022, 0.055] | 0.037–0.037 |
| Precision at t | 0.561 [0.469, 0.667] | 0.561–0.561 |
| F1 at t | 0.087 [0.060, 0.116] | 0.087–0.087 |

Clean false alarms at t: 0.037 [0.021, 0.054] (benign clusters); by benign source: claude 0.038 [0.019, 0.058], gpt 0.034 [0.006, 0.082].
Slot selection: injected 0.502 [0.399, 0.606] vs reference 0.250; clean 0.255 [0.201, 0.305].

## test_ood

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.510 [0.484, 0.537] | 0.510–0.510 |
| FPR at 95% TPR | 0.941 [0.919, 0.959] | 0.941–0.941 |
| TPR at 1% FPR | 0.012 [0.000, 0.021] | 0.012–0.012 |
| Pair accuracy (ties ½) | 0.529 [0.462, 0.596] | 0.529–0.529 |
| Pair accuracy (ties wrong) | 0.527 [0.460, 0.594] | 0.527–0.527 |
| Tied pairs | 3.000 [0.000, 7.000] | 3.000–3.000 |
| TPR at t | 0.063 [0.046, 0.081] | 0.063–0.063 |
| Clean FPR at t | 0.072 [0.053, 0.092] | 0.072–0.072 |
| Precision at t | 0.465 [0.380, 0.552] | 0.465–0.465 |
| F1 at t | 0.110 [0.082, 0.140] | 0.110–0.110 |

Clean false alarms at t: 0.072 [0.047, 0.099] (benign clusters); by benign source: claude 0.083 [0.059, 0.113], gpt 0.009 [0.000, 0.025].
Slot selection: injected 0.192 [0.138, 0.255] vs reference 0.250; clean 0.272 [0.216, 0.329].
