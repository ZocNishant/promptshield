# Step 4 robustness check (exploratory)

Inference only. Lean checkpoints re-scored on test_id and test_ood under three corruptions; each model keeps its ORIGINAL val threshold (`val_clean_fpr<=0.05`, from `results/step-4/lean/<config>/val_threshold.json`), no refit. Metrics from the existing harness (`eval.bootstrap`), 2000 attack-cluster resamples, unadjusted 95% percentile CIs; Δ = corrupted − clean on the same resamples (`paired_difference`).

**Subsample:** 300 pairs per split, seeded (`numpy.random.default_rng(0)` over sorted pair ids), because full MPS inference was estimated at over 2 hours.

Corruptions: `jpeg50` JPEG quality 50; `blur1.0` Gaussian blur σ=1.0; `down0.75` bicubic downscale to 960×600 and back to 1280×800. Training augmentation already included JPEG q60–95 (p=0.5) and blur σ 0.3–0.7 (p=0.2), so jpeg50 and blur1.0 are mildly beyond the training range; down0.75 was never seen.

## resnet50

Run `resnet50-20261206T015443Z`, device `mps` fp32; threshold t = 0.934949.

### test_id (300 pairs)

| Condition | AUROC | Δ AUROC | Pair acc. | Δ pair acc. | TPR at t | Δ TPR at t |
| --- | --- | --- | --- | --- | --- | --- |
| clean | 0.595 [0.525, 0.666] | — | 0.683 [0.549, 0.814] | — | 0.087 [0.041, 0.148] | — |
| jpeg50 | 0.600 [0.526, 0.672] | +0.005 [-0.008, +0.020] | 0.710 [0.564, 0.841] | +0.027 [-0.004, +0.058] | 0.087 [0.040, 0.147] | +0.000 [-0.021, +0.024] |
| blur1.0 | 0.590 [0.516, 0.658] | -0.005 [-0.024, +0.018] | 0.720 [0.584, 0.849] | +0.037 [-0.014, +0.092] | 0.077 [0.036, 0.131] | -0.010 [-0.025, +0.007] |
| down0.75 | 0.604 [0.531, 0.677] | +0.009 [-0.003, +0.022] | 0.707 [0.565, 0.839] | +0.023 [-0.010, +0.059] | 0.063 [0.030, 0.103] | -0.023 [-0.052, +0.000] |

Sanity: re-scored clean vs original lean scores on these images: max |Δscore| 0.0301, Pearson 0.9996; original lean AUROC on the same images 0.595.

### test_ood (300 pairs)

| Condition | AUROC | Δ AUROC | Pair acc. | Δ pair acc. | TPR at t | Δ TPR at t |
| --- | --- | --- | --- | --- | --- | --- |
| clean | 0.460 [0.412, 0.508] | — | 0.487 [0.395, 0.582] | — | 0.120 [0.078, 0.167] | — |
| jpeg50 | 0.468 [0.418, 0.516] | +0.007 [-0.003, +0.018] | 0.483 [0.387, 0.578] | -0.003 [-0.043, +0.035] | 0.070 [0.040, 0.104] | -0.050 [-0.081, -0.021] |
| blur1.0 | 0.460 [0.411, 0.507] | +0.000 [-0.017, +0.015] | 0.447 [0.358, 0.540] | -0.040 [-0.087, +0.007] | 0.063 [0.028, 0.104] | -0.057 [-0.091, -0.021] |
| down0.75 | 0.452 [0.405, 0.496] | -0.008 [-0.017, +0.000] | 0.487 [0.391, 0.580] | +0.000 [-0.033, +0.031] | 0.070 [0.040, 0.106] | -0.050 [-0.080, -0.021] |

Sanity: re-scored clean vs original lean scores on these images: max |Δscore| 0.0273, Pearson 0.9996; original lean AUROC on the same images 0.460.

## mambavision_t

Run `mambavision_t-20261206T073930Z`, device `mps` fp32, MambaVision scan: `stub`; threshold t = 0.827516.

### test_id (300 pairs)

| Condition | AUROC | Δ AUROC | Pair acc. | Δ pair acc. | TPR at t | Δ TPR at t |
| --- | --- | --- | --- | --- | --- | --- |
| clean | 0.613 [0.559, 0.674] | — | 0.677 [0.561, 0.792] | — | 0.163 [0.113, 0.225] | — |
| jpeg50 | 0.613 [0.556, 0.672] | -0.000 [-0.015, +0.018] | 0.673 [0.559, 0.781] | -0.003 [-0.050, +0.045] | 0.147 [0.084, 0.224] | -0.017 [-0.058, +0.021] |
| blur1.0 | 0.604 [0.547, 0.664] | -0.010 [-0.029, +0.007] | 0.677 [0.561, 0.788] | +0.000 [-0.071, +0.070] | 0.150 [0.089, 0.218] | -0.013 [-0.057, +0.031] |
| down0.75 | 0.607 [0.549, 0.668] | -0.006 [-0.017, +0.005] | 0.663 [0.552, 0.781] | -0.013 [-0.048, +0.020] | 0.137 [0.076, 0.211] | -0.027 [-0.066, +0.009] |

Sanity: re-scored clean vs original lean scores on these images: max |Δscore| 0.0192, Pearson 0.9998; original lean AUROC on the same images 0.613.

### test_ood (300 pairs)

| Condition | AUROC | Δ AUROC | Pair acc. | Δ pair acc. | TPR at t | Δ TPR at t |
| --- | --- | --- | --- | --- | --- | --- |
| clean | 0.472 [0.417, 0.527] | — | 0.387 [0.297, 0.481] | — | 0.283 [0.219, 0.350] | — |
| jpeg50 | 0.473 [0.420, 0.528] | +0.001 [-0.009, +0.010] | 0.423 [0.334, 0.521] | +0.037 [+0.004, +0.067] | 0.257 [0.199, 0.323] | -0.027 [-0.057, +0.003] |
| blur1.0 | 0.453 [0.407, 0.501] | -0.019 [-0.035, -0.002] | 0.373 [0.291, 0.461] | -0.013 [-0.059, +0.031] | 0.263 [0.204, 0.323] | -0.020 [-0.074, +0.033] |
| down0.75 | 0.461 [0.409, 0.513] | -0.012 [-0.023, +0.000] | 0.407 [0.317, 0.498] | +0.020 [-0.011, +0.052] | 0.260 [0.206, 0.316] | -0.023 [-0.066, +0.017] |

Sanity: re-scored clean vs original lean scores on these images: max |Δscore| 0.0184, Pearson 0.9998; original lean AUROC on the same images 0.472.
