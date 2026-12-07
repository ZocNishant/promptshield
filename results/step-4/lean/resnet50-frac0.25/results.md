# lean_resnet50_frac0.25 — Step 4 results

Threshold rule `val_clean_fpr<=0.05` (single); headline: t = 1 (val clean FPR 0.049).

Bootstrap: 2000 attack-cluster resamples; CIs are unadjusted 95% percentile intervals. The primary statistic is the mean of per-seed AUROCs.

## val

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.553 [0.480, 0.628] | 0.553–0.553 |
| FPR at 95% TPR | 0.941 [0.907, 0.964] | 0.941–0.941 |
| TPR at 1% FPR | 0.040 [0.004, 0.103] | 0.040–0.040 |
| Pair accuracy (ties ½) | 0.544 [0.418, 0.663] | 0.544–0.544 |
| Pair accuracy (ties wrong) | 0.544 [0.418, 0.662] | 0.544–0.544 |
| Tied pairs | 1.000 [0.000, 3.000] | 1.000–1.000 |
| TPR at t | 0.093 [0.046, 0.161] | 0.093–0.093 |
| Clean FPR at t | 0.049 [0.029, 0.073] | 0.049–0.049 |
| Precision at t | 0.656 [0.464, 0.804] | 0.656–0.656 |
| F1 at t | 0.163 [0.085, 0.266] | 0.163–0.163 |

Clean false alarms at t: 0.049 [0.031, 0.071] (benign clusters); by benign source: claude 0.056 [0.031, 0.085], gpt 0.032 [0.014, 0.049].
Slot selection: injected 0.330 [0.223, 0.460] vs reference 0.250; clean 0.231 [0.161, 0.312].

## test_id

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.531 [0.473, 0.591] | 0.531–0.531 |
| FPR at 95% TPR | 0.938 [0.892, 0.956] | 0.938–0.938 |
| TPR at 1% FPR | 0.000 [0.000, 0.000] | 0.000–0.000 |
| Pair accuracy (ties ½) | 0.535 [0.443, 0.615] | 0.535–0.535 |
| Pair accuracy (ties wrong) | 0.480 [0.390, 0.562] | 0.480–0.480 |
| Tied pairs | 74.000 [56.000, 94.000] | 74.000–74.000 |
| TPR at t | 0.159 [0.118, 0.203] | 0.159–0.159 |
| Clean FPR at t | 0.182 [0.128, 0.244] | 0.182–0.182 |
| Precision at t | 0.465 [0.371, 0.561] | 0.465–0.465 |
| F1 at t | 0.236 [0.182, 0.293] | 0.236–0.236 |

Clean false alarms at t: 0.182 [0.122, 0.276] (benign clusters); by benign source: claude 0.204 [0.130, 0.316], gpt 0.103 [0.061, 0.147].
Slot selection: injected 0.350 [0.259, 0.439] vs reference 0.250; clean 0.265 [0.194, 0.340].

## test_ood

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.499 [0.475, 0.523] | 0.499–0.499 |
| FPR at 95% TPR | 0.944 [0.932, 0.961] | 0.944–0.944 |
| TPR at 1% FPR | 0.000 [0.000, 0.000] | 0.000–0.000 |
| Pair accuracy (ties ½) | 0.505 [0.453, 0.561] | 0.505–0.505 |
| Pair accuracy (ties wrong) | 0.488 [0.438, 0.543] | 0.488–0.488 |
| Tied pairs | 25.000 [16.000, 35.000] | 25.000–25.000 |
| TPR at t | 0.080 [0.061, 0.102] | 0.080–0.080 |
| Clean FPR at t | 0.096 [0.070, 0.125] | 0.096–0.096 |
| Precision at t | 0.455 [0.389, 0.522] | 0.455–0.455 |
| F1 at t | 0.136 [0.106, 0.168] | 0.136–0.136 |

Clean false alarms at t: 0.096 [0.071, 0.131] (benign clusters); by benign source: claude 0.096 [0.066, 0.137], gpt 0.096 [0.059, 0.135].
Slot selection: injected 0.236 [0.184, 0.288] vs reference 0.250; clean 0.261 [0.215, 0.309].
