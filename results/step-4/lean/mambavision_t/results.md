# lean_mambavision_t — Step 4 results

Threshold rule `val_clean_fpr<=0.05` (single); headline: t = 0.827516 (val clean FPR 0.049).

Bootstrap: 2000 attack-cluster resamples; CIs are unadjusted 95% percentile intervals. The primary statistic is the mean of per-seed AUROCs.

## val

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.618 [0.550, 0.692] | 0.618–0.618 |
| FPR at 95% TPR | 0.930 [0.890, 0.960] | 0.930–0.930 |
| TPR at 1% FPR | 0.114 [0.040, 0.220] | 0.114–0.114 |
| Pair accuracy (ties ½) | 0.656 [0.545, 0.761] | 0.656–0.656 |
| Pair accuracy (ties wrong) | 0.656 [0.545, 0.761] | 0.656–0.656 |
| Tied pairs | 0.000 [0.000, 0.000] | 0.000–0.000 |
| TPR at t | 0.199 [0.094, 0.319] | 0.199–0.199 |
| Clean FPR at t | 0.049 [0.031, 0.068] | 0.049–0.049 |
| Precision at t | 0.802 [0.661, 0.887] | 0.802–0.802 |
| F1 at t | 0.318 [0.165, 0.467] | 0.318–0.318 |

Clean false alarms at t: 0.049 [0.031, 0.067] (benign clusters); by benign source: claude 0.054 [0.033, 0.073], gpt 0.037 [0.005, 0.075].
Slot selection: injected 0.433 [0.323, 0.560] vs reference 0.250; clean 0.240 [0.198, 0.280].

## test_id

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.601 [0.551, 0.654] | 0.601–0.601 |
| FPR at 95% TPR | 0.904 [0.867, 0.945] | 0.904–0.904 |
| TPR at 1% FPR | 0.041 [0.013, 0.088] | 0.041–0.041 |
| Pair accuracy (ties ½) | 0.674 [0.572, 0.770] | 0.674–0.674 |
| Pair accuracy (ties wrong) | 0.674 [0.572, 0.770] | 0.674–0.674 |
| Tied pairs | 0.000 [0.000, 0.000] | 0.000–0.000 |
| TPR at t | 0.175 [0.121, 0.244] | 0.175–0.175 |
| Clean FPR at t | 0.080 [0.058, 0.103] | 0.080–0.080 |
| Precision at t | 0.686 [0.616, 0.753] | 0.686–0.686 |
| F1 at t | 0.279 [0.203, 0.366] | 0.279–0.279 |

Clean false alarms at t: 0.080 [0.057, 0.106] (benign clusters); by benign source: claude 0.095 [0.068, 0.124], gpt 0.027 [0.006, 0.052].
Slot selection: injected 0.439 [0.345, 0.531] vs reference 0.250; clean 0.240 [0.185, 0.293].

## test_ood

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.483 [0.443, 0.526] | 0.483–0.483 |
| FPR at 95% TPR | 0.965 [0.948, 0.978] | 0.965–0.965 |
| TPR at 1% FPR | 0.017 [0.005, 0.041] | 0.017–0.017 |
| Pair accuracy (ties ½) | 0.424 [0.347, 0.508] | 0.424–0.424 |
| Pair accuracy (ties wrong) | 0.424 [0.347, 0.508] | 0.424–0.424 |
| Tied pairs | 0.000 [0.000, 0.000] | 0.000–0.000 |
| TPR at t | 0.308 [0.253, 0.366] | 0.308–0.308 |
| Clean FPR at t | 0.315 [0.272, 0.359] | 0.315–0.315 |
| Precision at t | 0.495 [0.442, 0.545] | 0.495–0.495 |
| F1 at t | 0.380 [0.325, 0.434] | 0.380–0.380 |

Clean false alarms at t: 0.315 [0.257, 0.371] (benign clusters); by benign source: claude 0.352 [0.296, 0.415], gpt 0.105 [0.085, 0.123].
Slot selection: injected 0.249 [0.192, 0.312] vs reference 0.250; clean 0.271 [0.221, 0.322].
