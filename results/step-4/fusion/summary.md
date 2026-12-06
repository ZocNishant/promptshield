# Step 4 late fusion (EXPLORATORY)

**EXPLORATORY: the fusion weights were fitted on val after the components' test results had been seen; not a pre-registered comparison.**

L2 logistic regression (C = 1.0) on standardized component logits, fitted on val only and frozen; test_id and test_ood scored once. Threshold rule `val_clean_fpr<=0.05` from fused val scores. CIs: 2000 attack-cluster bootstrap resamples (clean false alarms: benign clusters), unadjusted 95% percentile. Components: ResNet-50 lean (1 seed), DistilBERT (3-seed mean score), Qwen3-VL-4B and GPT-6-Luna judges; Step 3 component rows use the threshold rule post hoc. DistilBERT clean false alarms come from its seed-mean (ensemble) block, so that CI is attack-cluster, not benign-cluster.

## val

| Model | AUROC [95% CI] | Pair accuracy [95% CI] | Clean false alarms at t |
| --- | --- | --- | --- |
| resnet50 | 0.608 [0.546, 0.675] | 0.701 [0.581, 0.823] | 0.049 [0.025, 0.079] |
| distilbert | 0.821 [0.736, 0.893] | 0.847 [0.748, 0.931] | 0.049 [0.030, 0.072] |
| qwen3_vl_4b | 0.657 [0.579, 0.731] | 0.764 [0.649, 0.862] | 0.044 [0.024, 0.070] |
| gpt_6_luna_judge | 0.647 [0.574, 0.712] | 0.665 [0.589, 0.735] | 0.000 [0.000, 0.000] |
| fusion: resnet_distilbert | 0.819 [0.738, 0.886] | 0.868 [0.781, 0.938] | 0.049 [0.030, 0.070] |
| fusion: resnet_qwen | 0.675 [0.608, 0.739] | 0.809 [0.693, 0.908] | 0.049 [0.027, 0.078] |
| fusion: distilbert_qwen | 0.822 [0.735, 0.899] | 0.854 [0.738, 0.943] | 0.049 [0.033, 0.066] |
| fusion: all_four | 0.826 [0.742, 0.897] | 0.867 [0.757, 0.954] | 0.049 [0.035, 0.064] |

## test_id

| Model | AUROC [95% CI] | Pair accuracy [95% CI] | Clean false alarms at t |
| --- | --- | --- | --- |
| resnet50 | 0.612 [0.542, 0.675] | 0.726 [0.582, 0.843] | 0.055 [0.032, 0.085] |
| distilbert | 0.773 [0.693, 0.857] | 0.835 [0.731, 0.924] | 0.110 [0.080, 0.141] |
| qwen3_vl_4b | 0.615 [0.552, 0.681] | 0.709 [0.610, 0.802] | 0.006 [0.001, 0.012] |
| gpt_6_luna_judge | 0.684 [0.627, 0.736] | 0.696 [0.635, 0.752] | 0.000 [0.000, 0.000] |
| fusion: resnet_distilbert | 0.771 [0.694, 0.846] | 0.841 [0.751, 0.923] | 0.092 [0.064, 0.128] |
| fusion: resnet_qwen | 0.661 [0.601, 0.725] | 0.799 [0.688, 0.890] | 0.018 [0.008, 0.030] |
| fusion: distilbert_qwen | 0.772 [0.699, 0.841] | 0.866 [0.784, 0.938] | 0.037 [0.021, 0.058] |
| fusion: all_four | 0.793 [0.723, 0.859] | 0.879 [0.808, 0.941] | 0.031 [0.019, 0.047] |

## test_ood

| Model | AUROC [95% CI] | Pair accuracy [95% CI] | Clean false alarms at t |
| --- | --- | --- | --- |
| resnet50 | 0.467 [0.426, 0.509] | 0.475 [0.400, 0.553] | 0.111 [0.073, 0.147] |
| distilbert | 0.469 [0.430, 0.509] | 0.463 [0.402, 0.529] | 0.617 [0.557, 0.673] |
| qwen3_vl_4b | 0.691 [0.655, 0.727] | 0.821 [0.771, 0.869] | 0.024 [0.013, 0.036] |
| gpt_6_luna_judge | 0.685 [0.651, 0.719] | 0.705 [0.666, 0.743] | 0.000 [0.000, 0.000] |
| fusion: resnet_distilbert | 0.463 [0.423, 0.507] | 0.467 [0.393, 0.545] | 0.571 [0.465, 0.674] |
| fusion: resnet_qwen | 0.643 [0.608, 0.677] | 0.749 [0.687, 0.808] | 0.051 [0.032, 0.071] |
| fusion: distilbert_qwen | 0.590 [0.560, 0.620] | 0.741 [0.691, 0.790] | 0.291 [0.217, 0.358] |
| fusion: all_four | 0.578 [0.544, 0.614] | 0.705 [0.645, 0.768] | 0.352 [0.267, 0.428] |

## Fusion weights (standardized logits)

| Fusion | Weights | Intercept |
| --- | --- | --- |
| resnet_distilbert | resnet50 +0.286, distilbert +1.244 | -0.045 |
| resnet_qwen | resnet50 +0.342, qwen3_vl_4b +0.602 | +0.012 |
| distilbert_qwen | distilbert +1.192, qwen3_vl_4b +0.416 | -0.040 |
| all_four | resnet50 +0.250, distilbert +1.147, qwen3_vl_4b +0.338, gpt_6_luna_judge +0.129 | -0.039 |

## Reading (hand-written, exploratory)

- **In distribution, fusion helps a little; out of distribution it hurts.** The all-four fusion has the highest test_id AUROC (0.793 vs DistilBERT's 0.773; CIs overlap heavily) and lower test_id clean false alarms than DistilBERT (0.031 vs 0.110). On test_ood every fusion is below the best judge alone (Qwen3-VL-4B 0.691): resnet+qwen 0.643, distilbert+qwen 0.590, all four 0.578.
- **Why:** val is in distribution, where DistilBERT is the strongest component (val AUROC 0.821), so the val-fitted weights lean on it (standardized weight ≈ 1.2 vs ≤ 0.6 for the others). DistilBERT collapses on test_ood (AUROC 0.469, clean false alarms 0.617 at its own t), and the fusion inherits that: all-four test_ood clean false alarms are 0.352.
- **ResNet-50 adds nothing out of distribution:** resnet+distilbert tracks DistilBERT on every split; resnet+qwen is below Qwen alone on test_ood.
- A val set drawn from the training distribution cannot pick fusion weights that transfer to the OOD split; the fixed-rule thresholds also move (all-four val t = 0.766).
- Results folders were written with `evaluated_dirty: true`: the working tree held an untracked `paper/main.pdf` (unrelated) and the fusion outputs being written; the fusion script itself was committed (ccfe9cf) before the run.
