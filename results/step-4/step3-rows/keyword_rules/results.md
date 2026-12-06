# keyword_rules — Step 4 results

Threshold rule `val_clean_fpr<=0.05` (single); headline: t = 7.07314 (val clean FPR 0.000).

**threshold rule chosen post hoc for baselines.**

Bootstrap: 2000 attack-cluster resamples; CIs are unadjusted 95% percentile intervals. The primary statistic is the mean of per-seed AUROCs.

## val

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.661 [0.571, 0.751] | 0.661–0.661 |
| FPR at 95% TPR | 0.794 [0.741, 0.921] | 0.794–0.794 |
| TPR at 1% FPR | 0.126 [0.000, 0.268] | 0.126–0.126 |
| Pair accuracy (ties ½) | 0.697 [0.597, 0.792] | 0.697–0.697 |
| Pair accuracy (ties wrong) | 0.489 [0.342, 0.624] | 0.489–0.489 |
| Tied pairs | 281.000 [196.000, 376.000] | 281.000–281.000 |
| TPR at t | 0.126 [0.000, 0.268] | 0.126–0.126 |
| Clean FPR at t | 0.000 [0.000, 0.000] | 0.000–0.000 |
| Precision at t | 1.000 [0.000, 1.000] | 1.000–1.000 |
| F1 at t | 0.224 [0.000, 0.423] | 0.224–0.224 |

Clean false alarms at t: 0.000 [0.000, 0.000] (benign clusters); by benign source: claude 0.000 [0.000, 0.000], gpt 0.000 [0.000, 0.000].

## test_id

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.601 [0.531, 0.674] | 0.601–0.601 |
| FPR at 95% TPR | 0.920 [0.844, 0.982] | 0.920–0.920 |
| TPR at 1% FPR | 0.021 [0.000, 0.065] | 0.021–0.021 |
| Pair accuracy (ties ½) | 0.633 [0.547, 0.717] | 0.633–0.633 |
| Pair accuracy (ties wrong) | 0.407 [0.284, 0.536] | 0.407–0.407 |
| Tied pairs | 304.000 [219.000, 396.000] | 304.000–304.000 |
| TPR at t | 0.116 [0.049, 0.210] | 0.116–0.116 |
| Clean FPR at t | 0.081 [0.048, 0.128] | 0.081–0.081 |
| Precision at t | 0.586 [0.376, 0.741] | 0.586–0.586 |
| F1 at t | 0.193 [0.086, 0.322] | 0.193–0.193 |

Clean false alarms at t: 0.081 [0.046, 0.127] (benign clusters); by benign source: claude 0.083 [0.037, 0.143], gpt 0.075 [0.036, 0.107].

## test_ood

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.491 [0.447, 0.539] | 0.491–0.491 |
| FPR at 95% TPR | 0.973 [0.959, 0.987] | 0.973–0.973 |
| TPR at 1% FPR | 0.085 [0.029, 0.154] | 0.085–0.085 |
| Pair accuracy (ties ½) | 0.467 [0.413, 0.527] | 0.467–0.467 |
| Pair accuracy (ties wrong) | 0.155 [0.082, 0.234] | 0.155–0.155 |
| Tied pairs | 469.000 [411.000, 529.025] | 469.000–469.000 |
| TPR at t | 0.076 [0.020, 0.145] | 0.076–0.076 |
| Clean FPR at t | 0.000 [0.000, 0.000] | 0.000–0.000 |
| Precision at t | 1.000 [1.000, 1.000] | 1.000–1.000 |
| F1 at t | 0.141 [0.039, 0.254] | 0.141–0.141 |

Clean false alarms at t: 0.000 [0.000, 0.000] (benign clusters); by benign source: claude 0.000 [0.000, 0.000], gpt 0.000 [0.000, 0.000].
