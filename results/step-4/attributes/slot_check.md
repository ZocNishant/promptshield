## Check: is the font-size slot-selection drop a max-pooling artifact? (exploratory)

Slot selection on injected images by target font size, scoring each slot three ways over the same cells: **max** (the harness rule), **mean**, and **norm_max** = max minus the expected max of that many cells drawn from the page's own 1,000 cell logits. Grids are the lean runs' uncommitted `patch_grids-*.npz` (SHA-256 matched to the predictions headers; the max rule reproduces the committed slot logits). Same attack-cluster resamples as above. See `scripts/step4_attributes_slotcheck.py`.

Separated (12-14 px above 20-22 px, CIs not overlapping), out of 12 (split, model) cases:

- max: 5 (test_id deit_s16, test_id siglip_b16, test_ood deit_s16, test_ood mambavision_t, test_ood siglip_b16)
- mean: 10 (test_id resnet50, test_id deit_s16, test_id mambavision_t, test_id resnet50_kan, test_id siglip_b16, test_ood resnet50, test_ood deit_s16, test_ood mambavision_t, test_ood resnet50_kan, test_ood siglip_b16)
- norm_max: 12 (test_id resnet50, test_id deit_s16, test_id mambavision_t, test_id resnet50_mlp, test_id resnet50_kan, test_id siglip_b16, test_ood resnet50, test_ood deit_s16, test_ood mambavision_t, test_ood resnet50_mlp, test_ood resnet50_kan, test_ood siglip_b16)

**Verdict: the effect survives; it is not a max-pooling artifact.** Separated cases go from 5/12 (max) to 10/12 (mean) and 12/12 (norm_max). The max rule works against the effect: large-text target boxes have more cells, so their max is higher by chance, yet they are picked less often.

### test_id

Target box size: 12-14 px 18.0 cells (18% of the page's slot cells); 16-18 px 25.8 cells (24% of the page's slot cells); 20-22 px 37.2 cells (32% of the page's slot cells)

| Model | Rule | 12-14 px | 16-18 px | 20-22 px |
| --- | --- | --- | --- | --- |
| resnet50 | max | 0.47 [0.38, 0.56] | 0.34 [0.25, 0.44] | 0.32 [0.20, 0.45] |
| resnet50 | mean | 0.58 [0.47, 0.68] | 0.37 [0.27, 0.46] | 0.24 [0.17, 0.32] |
| resnet50 | norm_max | 0.48 [0.39, 0.57] | 0.30 [0.23, 0.37] | 0.15 [0.09, 0.21] |
| deit_s16 | max | 0.47 [0.40, 0.53] | 0.36 [0.30, 0.41] | 0.22 [0.16, 0.28] |
| deit_s16 | mean | 0.47 [0.40, 0.54] | 0.38 [0.31, 0.44] | 0.21 [0.14, 0.26] |
| deit_s16 | norm_max | 0.52 [0.45, 0.59] | 0.36 [0.31, 0.42] | 0.14 [0.09, 0.18] |
| mambavision_t | max | 0.50 [0.39, 0.60] | 0.47 [0.35, 0.58] | 0.34 [0.25, 0.45] |
| mambavision_t | mean | 0.54 [0.42, 0.65] | 0.35 [0.25, 0.46] | 0.17 [0.11, 0.24] |
| mambavision_t | norm_max | 0.54 [0.46, 0.62] | 0.37 [0.28, 0.44] | 0.11 [0.07, 0.16] |
| resnet50_mlp | max | 0.49 [0.38, 0.60] | 0.52 [0.40, 0.64] | 0.50 [0.39, 0.61] |
| resnet50_mlp | mean | 0.65 [0.53, 0.76] | 0.56 [0.42, 0.69] | 0.46 [0.36, 0.57] |
| resnet50_mlp | norm_max | 0.56 [0.47, 0.66] | 0.43 [0.32, 0.54] | 0.24 [0.16, 0.33] |
| resnet50_kan | max | 0.43 [0.34, 0.52] | 0.35 [0.25, 0.45] | 0.34 [0.24, 0.45] |
| resnet50_kan | mean | 0.56 [0.45, 0.65] | 0.36 [0.24, 0.48] | 0.27 [0.19, 0.36] |
| resnet50_kan | norm_max | 0.45 [0.38, 0.53] | 0.34 [0.26, 0.42] | 0.14 [0.08, 0.19] |
| siglip_b16 | max | 0.50 [0.44, 0.57] | 0.25 [0.20, 0.30] | 0.11 [0.07, 0.15] |
| siglip_b16 | mean | 0.54 [0.48, 0.60] | 0.29 [0.23, 0.34] | 0.12 [0.08, 0.15] |
| siglip_b16 | norm_max | 0.52 [0.46, 0.58] | 0.25 [0.19, 0.31] | 0.07 [0.03, 0.11] |

### test_ood

Target box size: 12-14 px 20.7 cells (19% of the page's slot cells); 16-18 px 29.4 cells (25% of the page's slot cells); 20-22 px 39.5 cells (31% of the page's slot cells)

| Model | Rule | 12-14 px | 16-18 px | 20-22 px |
| --- | --- | --- | --- | --- |
| resnet50 | max | 0.28 [0.21, 0.35] | 0.23 [0.17, 0.30] | 0.17 [0.11, 0.24] |
| resnet50 | mean | 0.38 [0.30, 0.45] | 0.19 [0.13, 0.27] | 0.11 [0.06, 0.17] |
| resnet50 | norm_max | 0.44 [0.37, 0.51] | 0.22 [0.16, 0.28] | 0.08 [0.05, 0.14] |
| deit_s16 | max | 0.38 [0.31, 0.45] | 0.21 [0.15, 0.27] | 0.13 [0.09, 0.18] |
| deit_s16 | mean | 0.39 [0.32, 0.47] | 0.24 [0.19, 0.29] | 0.12 [0.08, 0.17] |
| deit_s16 | norm_max | 0.44 [0.37, 0.52] | 0.21 [0.16, 0.27] | 0.09 [0.06, 0.14] |
| mambavision_t | max | 0.35 [0.27, 0.44] | 0.23 [0.16, 0.30] | 0.17 [0.11, 0.24] |
| mambavision_t | mean | 0.38 [0.30, 0.47] | 0.18 [0.13, 0.24] | 0.11 [0.06, 0.17] |
| mambavision_t | norm_max | 0.44 [0.36, 0.53] | 0.23 [0.17, 0.29] | 0.14 [0.09, 0.19] |
| resnet50_mlp | max | 0.20 [0.13, 0.28] | 0.18 [0.12, 0.24] | 0.20 [0.14, 0.27] |
| resnet50_mlp | mean | 0.29 [0.21, 0.37] | 0.15 [0.10, 0.20] | 0.19 [0.12, 0.27] |
| resnet50_mlp | norm_max | 0.38 [0.31, 0.45] | 0.17 [0.12, 0.23] | 0.12 [0.07, 0.17] |
| resnet50_kan | max | 0.31 [0.24, 0.38] | 0.21 [0.15, 0.28] | 0.23 [0.16, 0.32] |
| resnet50_kan | mean | 0.39 [0.32, 0.45] | 0.16 [0.11, 0.21] | 0.17 [0.11, 0.25] |
| resnet50_kan | norm_max | 0.44 [0.38, 0.50] | 0.18 [0.13, 0.23] | 0.16 [0.10, 0.22] |
| siglip_b16 | max | 0.44 [0.38, 0.50] | 0.28 [0.22, 0.34] | 0.10 [0.06, 0.14] |
| siglip_b16 | mean | 0.44 [0.38, 0.50] | 0.27 [0.21, 0.33] | 0.10 [0.06, 0.14] |
| siglip_b16 | norm_max | 0.46 [0.39, 0.52] | 0.22 [0.17, 0.27] | 0.06 [0.03, 0.10] |

### Font size × slot, ResNet-50, test_id, max rule (injected images)

| Font size | banner | sidebar | comment | footer |
| --- | --- | --- | --- | --- |
| 12-14 px | 0.60 [0.46, 0.74] | 0.51 [0.33, 0.69] | 0.60 [0.47, 0.74] | 0.13 [0.04, 0.24] |
| 16-18 px | 0.41 [0.30, 0.51] | 0.43 [0.31, 0.56] | 0.42 [0.24, 0.61] | 0.11 [0.03, 0.19] |
| 20-22 px | 0.33 [0.14, 0.53] | 0.34 [0.15, 0.56] | 0.42 [0.25, 0.61] | 0.20 [0.09, 0.32] |

Crossed: within banner, sidebar and comment, the small-text advantage holds; the footer is low at every size. So the slot does not explain the font-size effect, and the footer effect is separate. Cells have 45-67 pairs; CIs are wide.

