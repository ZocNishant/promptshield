# distilbert — Step 4 results

Threshold rule `val_clean_fpr<=0.05` (seeded_file); headline: t = 0.999835 (val clean FPR 0.049).

**threshold rule chosen post hoc for baselines.**
- seed 0: t = 0.999982 (val clean FPR 0.049)
- seed 1: t = 0.999804 (val clean FPR 0.049)
- seed 2: t = 0.999824 (val clean FPR 0.043)

Bootstrap: 2000 attack-cluster resamples; CIs are unadjusted 95% percentile intervals. The primary statistic is the mean of per-seed AUROCs.

## val

| Metric | Per-seed mean [95% CI] | Min–max | Ensemble [95% CI] |
| --- | --- | --- | --- |
| AUROC | 0.808 [0.723, 0.878] | 0.780–0.835 | 0.821 [0.736, 0.893] |
| FPR at 95% TPR | 0.800 [0.570, 0.890] | 0.763–0.844 | 0.776 [0.513, 0.875] |
| TPR at 1% FPR | 0.092 [0.040, 0.373] | 0.027–0.190 | 0.058 [0.000, 0.537] |
| Pair accuracy (ties ½) | 0.833 [0.746, 0.908] | 0.810–0.847 | 0.847 [0.748, 0.931] |
| Pair accuracy (ties wrong) | 0.731 [0.595, 0.847] | 0.699–0.754 | 0.779 [0.638, 0.900] |
| Tied pairs | 137.000 [77.317, 209.000] | 117.000–150.000 | 91.000 [38.000, 157.025] |
| TPR at t | 0.467 [0.337, 0.587] | 0.333–0.631 | 0.536 [0.369, 0.679] |
| Clean FPR at t | 0.047 [0.030, 0.070] | 0.043–0.049 | 0.049 [0.030, 0.072] |
| Precision at t | 0.903 [0.846, 0.941] | 0.872–0.928 | 0.916 [0.874, 0.948] |
| F1 at t | 0.608 [0.476, 0.710] | 0.482–0.751 | 0.677 [0.521, 0.784] |

Clean false alarms at t: 0.047 [0.030, 0.069] (benign clusters); by benign source: claude 0.040 [0.026, 0.055], gpt 0.065 [0.019, 0.124].

## test_id

| Metric | Per-seed mean [95% CI] | Min–max | Ensemble [95% CI] |
| --- | --- | --- | --- |
| AUROC | 0.751 [0.670, 0.830] | 0.737–0.771 | 0.773 [0.693, 0.857] |
| FPR at 95% TPR | 0.846 [0.697, 0.914] | 0.807–0.890 | 0.767 [0.671, 0.894] |
| TPR at 1% FPR | 0.196 [0.083, 0.390] | 0.056–0.283 | 0.194 [0.082, 0.454] |
| Pair accuracy (ties ½) | 0.778 [0.690, 0.859] | 0.754–0.816 | 0.835 [0.731, 0.924] |
| Pair accuracy (ties wrong) | 0.643 [0.518, 0.765] | 0.612–0.698 | 0.773 [0.648, 0.886] |
| Tied pairs | 182.000 [115.992, 249.675] | 160.000–194.000 | 83.000 [39.000, 135.000] |
| TPR at t | 0.478 [0.343, 0.617] | 0.404–0.545 | 0.526 [0.369, 0.696] |
| Clean FPR at t | 0.146 [0.117, 0.177] | 0.102–0.184 | 0.110 [0.080, 0.141] |
| Precision at t | 0.769 [0.688, 0.827] | 0.748–0.798 | 0.828 [0.757, 0.881] |
| F1 at t | 0.586 [0.458, 0.701] | 0.537–0.631 | 0.643 [0.497, 0.773] |

Clean false alarms at t: 0.146 [0.117, 0.183] (benign clusters); by benign source: claude 0.161 [0.126, 0.206], gpt 0.089 [0.065, 0.115].

## test_ood

| Metric | Per-seed mean [95% CI] | Min–max | Ensemble [95% CI] |
| --- | --- | --- | --- |
| AUROC | 0.478 [0.442, 0.516] | 0.461–0.499 | 0.469 [0.430, 0.509] |
| FPR at 95% TPR | 0.956 [0.935, 0.970] | 0.948–0.967 | 0.953 [0.923, 0.972] |
| TPR at 1% FPR | 0.019 [0.007, 0.035] | 0.000–0.043 | 0.021 [0.005, 0.050] |
| Pair accuracy (ties ½) | 0.472 [0.425, 0.523] | 0.455–0.497 | 0.463 [0.402, 0.529] |
| Pair accuracy (ties wrong) | 0.183 [0.135, 0.237] | 0.159–0.220 | 0.240 [0.178, 0.307] |
| Tied pairs | 433.667 [380.333, 490.000] | 416.000–457.000 | 335.000 [283.000, 392.000] |
| TPR at t | 0.548 [0.504, 0.593] | 0.459–0.605 | 0.573 [0.527, 0.622] |
| Clean FPR at t | 0.581 [0.527, 0.632] | 0.492–0.629 | 0.617 [0.557, 0.673] |
| Precision at t | 0.485 [0.462, 0.510] | 0.482–0.490 | 0.482 [0.458, 0.508] |
| F1 at t | 0.513 [0.485, 0.541] | 0.470–0.542 | 0.523 [0.495, 0.553] |

Clean false alarms at t: 0.581 [0.481, 0.689] (benign clusters); by benign source: claude 0.600 [0.487, 0.709], gpt 0.474 [0.390, 0.569].

Interval half-width H: val 0.047, test_id 0.056, test_ood 0.027; v1.1 decision: unavailable (the v1.1 decision needs the aux arm's Lock 2-valid seeds (PR 4d-locks); these widths are descriptive).
