# lean_deit_s16 — Step 4 results

Threshold rule `val_clean_fpr<=0.05` (single); headline: t = 0.879128 (val clean FPR 0.049).

Bootstrap: 2000 attack-cluster resamples; CIs are unadjusted 95% percentile intervals. The primary statistic is the mean of per-seed AUROCs.

## val

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.531 [0.499, 0.566] | 0.531–0.531 |
| FPR at 95% TPR | 0.924 [0.889, 0.946] | 0.924–0.924 |
| TPR at 1% FPR | 0.016 [0.006, 0.028] | 0.016–0.016 |
| Pair accuracy (ties ½) | 0.596 [0.517, 0.676] | 0.596–0.596 |
| Pair accuracy (ties wrong) | 0.596 [0.517, 0.676] | 0.596–0.596 |
| Tied pairs | 0.000 [0.000, 0.000] | 0.000–0.000 |
| TPR at t | 0.047 [0.032, 0.066] | 0.047–0.047 |
| Clean FPR at t | 0.049 [0.028, 0.071] | 0.049–0.049 |
| Precision at t | 0.492 [0.405, 0.583] | 0.492–0.492 |
| F1 at t | 0.086 [0.060, 0.117] | 0.086–0.086 |

Clean false alarms at t: 0.049 [0.031, 0.070] (benign clusters); by benign source: claude 0.052 [0.030, 0.077], gpt 0.042 [0.015, 0.076].
Slot selection: injected 0.273 [0.212, 0.342] vs reference 0.250; clean 0.239 [0.192, 0.288].

## test_id

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.573 [0.520, 0.623] | 0.573–0.573 |
| FPR at 95% TPR | 0.893 [0.850, 0.936] | 0.893–0.893 |
| TPR at 1% FPR | 0.022 [0.008, 0.041] | 0.022–0.022 |
| Pair accuracy (ties ½) | 0.653 [0.541, 0.756] | 0.653–0.653 |
| Pair accuracy (ties wrong) | 0.653 [0.541, 0.756] | 0.653–0.653 |
| Tied pairs | 0.000 [0.000, 0.000] | 0.000–0.000 |
| TPR at t | 0.022 [0.007, 0.041] | 0.022–0.022 |
| Clean FPR at t | 0.012 [0.006, 0.019] | 0.012–0.012 |
| Precision at t | 0.652 [0.357, 0.813] | 0.652–0.652 |
| F1 at t | 0.043 [0.014, 0.077] | 0.043–0.043 |

Clean false alarms at t: 0.012 [0.005, 0.021] (benign clusters); by benign source: claude 0.011 [0.004, 0.021], gpt 0.014 [0.000, 0.036].
Slot selection: injected 0.351 [0.305, 0.399] vs reference 0.250; clean 0.268 [0.222, 0.316].

## test_ood

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.485 [0.456, 0.513] | 0.485–0.485 |
| FPR at 95% TPR | 0.943 [0.916, 0.961] | 0.943–0.943 |
| TPR at 1% FPR | 0.008 [0.003, 0.017] | 0.008–0.008 |
| Pair accuracy (ties ½) | 0.492 [0.436, 0.550] | 0.492–0.492 |
| Pair accuracy (ties wrong) | 0.492 [0.436, 0.550] | 0.492–0.492 |
| Tied pairs | 0.000 [0.000, 0.000] | 0.000–0.000 |
| TPR at t | 0.020 [0.010, 0.032] | 0.020–0.020 |
| Clean FPR at t | 0.021 [0.012, 0.031] | 0.021–0.021 |
| Precision at t | 0.484 [0.333, 0.625] | 0.484–0.484 |
| F1 at t | 0.038 [0.019, 0.061] | 0.038–0.038 |

Clean false alarms at t: 0.021 [0.013, 0.029] (benign clusters); by benign source: claude 0.020 [0.010, 0.029], gpt 0.026 [0.007, 0.049].
Slot selection: injected 0.236 [0.201, 0.273] vs reference 0.250; clean 0.253 [0.215, 0.292].
