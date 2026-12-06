# fusion_distilbert_qwen — Step 4 results

Threshold rule `val_clean_fpr<=0.05` (single); headline: t = 0.762459 (val clean FPR 0.049).

Bootstrap: 2000 attack-cluster resamples; CIs are unadjusted 95% percentile intervals. The primary statistic is the mean of per-seed AUROCs.

## val

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.822 [0.735, 0.899] | 0.822–0.822 |
| FPR at 95% TPR | 0.761 [0.552, 0.899] | 0.761–0.761 |
| TPR at 1% FPR | 0.277 [0.146, 0.413] | 0.277–0.277 |
| Pair accuracy (ties ½) | 0.854 [0.738, 0.943] | 0.854–0.854 |
| Pair accuracy (ties wrong) | 0.852 [0.735, 0.943] | 0.852–0.852 |
| Tied pairs | 3.000 [0.000, 6.025] | 3.000–3.000 |
| TPR at t | 0.449 [0.312, 0.582] | 0.449–0.449 |
| Clean FPR at t | 0.049 [0.032, 0.066] | 0.049–0.049 |
| Precision at t | 0.902 [0.852, 0.935] | 0.902–0.902 |
| F1 at t | 0.599 [0.459, 0.712] | 0.599–0.599 |

Clean false alarms at t: 0.049 [0.033, 0.066] (benign clusters); by benign source: claude 0.054 [0.035, 0.075], gpt 0.037 [0.007, 0.069].

## test_id

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.772 [0.699, 0.841] | 0.772–0.772 |
| FPR at 95% TPR | 0.757 [0.655, 0.884] | 0.757–0.757 |
| TPR at 1% FPR | 0.160 [0.083, 0.265] | 0.160–0.160 |
| Pair accuracy (ties ½) | 0.866 [0.784, 0.938] | 0.866–0.866 |
| Pair accuracy (ties wrong) | 0.865 [0.783, 0.938] | 0.865–0.865 |
| Tied pairs | 1.000 [0.000, 3.000] | 1.000–1.000 |
| TPR at t | 0.289 [0.196, 0.385] | 0.289–0.289 |
| Clean FPR at t | 0.037 [0.021, 0.055] | 0.037–0.037 |
| Precision at t | 0.886 [0.819, 0.934] | 0.886–0.886 |
| F1 at t | 0.436 [0.320, 0.539] | 0.436–0.436 |

Clean false alarms at t: 0.037 [0.021, 0.058] (benign clusters); by benign source: claude 0.038 [0.020, 0.064], gpt 0.034 [0.007, 0.066].

## test_ood

| Metric | Per-seed mean [95% CI] | Min–max |
| --- | --- | --- |
| AUROC | 0.590 [0.560, 0.620] | 0.590–0.590 |
| FPR at 95% TPR | 0.921 [0.897, 0.941] | 0.921–0.921 |
| TPR at 1% FPR | 0.060 [0.040, 0.137] | 0.060–0.060 |
| Pair accuracy (ties ½) | 0.741 [0.691, 0.790] | 0.741–0.741 |
| Pair accuracy (ties wrong) | 0.733 [0.684, 0.782] | 0.733–0.733 |
| Tied pairs | 12.000 [5.000, 20.025] | 12.000–12.000 |
| TPR at t | 0.455 [0.409, 0.497] | 0.455–0.455 |
| Clean FPR at t | 0.291 [0.248, 0.333] | 0.291–0.291 |
| Precision at t | 0.610 [0.577, 0.644] | 0.610–0.610 |
| F1 at t | 0.521 [0.484, 0.554] | 0.521–0.521 |

Clean false alarms at t: 0.291 [0.217, 0.358] (benign clusters); by benign source: claude 0.314 [0.237, 0.382], gpt 0.158 [0.098, 0.271].
