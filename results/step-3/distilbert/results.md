# Results: distilbert

- Dataset fingerprint: `061933e90872ff578742060a446cfdeaf7ae7636e4abfab7a851949735d313e6`
- Split file SHA-256: `fbe81aa93757f350f4d3c00f7a93a06780657f10d589649e5b244be6abec38eb`
- Val threshold (best F1 on val, frozen for test): `0.9668975075085958`
- Bootstrap resamples: 2000
- Created at: 2026-12-04T04:30:55.404088+00:00 (harness commit `c9e667550be0363f71f3dbee828a3f01561f86c4`)

Input: **whole-page OCR blocks**.

TPR at 1% FPR is coarse: it is decided by the few highest-scoring clean images.

- val: TPR at 1% FPR rests on 675 clean images (1% = 6.8 images).
- test_id: TPR at 1% FPR rests on 675 clean images (1% = 6.8 images).
- test_ood: TPR at 1% FPR rests on 750 clean images (1% = 7.5 images).

## Overall

### val

| Metric | Value | 95% CI (attack clusters) | 95% CI (benign clusters, check) |
| --- | --- | --- | --- |
| AUROC | 0.821 | [0.736, 0.893] | [0.745, 0.883] |
| FPR at 95% TPR | 0.776 | [0.513, 0.875] | [0.593, 0.875] |
| TPR at 1% FPR | 0.058 | [0.000, 0.537] | [0.003, 0.525] |
| Pair accuracy | 0.847 | [0.748, 0.931] | [0.754, 0.920] |
| F1 | 0.758 | [0.676, 0.824] | [0.686, 0.814] |
| Precision | 0.727 | [0.679, 0.768] | [0.682, 0.766] |
| Recall | 0.793 | [0.663, 0.902] | [0.685, 0.885] |

1350 images (675 injected, 675 clean), 675 pairs, 24 attack clusters, 29 benign clusters.

### test_id

| Metric | Value | 95% CI (attack clusters) | 95% CI (benign clusters, check) |
| --- | --- | --- | --- |
| AUROC | 0.773 | [0.693, 0.857] | [0.694, 0.843] |
| FPR at 95% TPR | 0.767 | [0.671, 0.894] | [0.687, 0.873] |
| TPR at 1% FPR | 0.194 | [0.082, 0.454] | [0.087, 0.436] |
| Pair accuracy | 0.835 | [0.731, 0.924] | [0.745, 0.908] |
| F1 | 0.694 | [0.637, 0.748] | [0.638, 0.745] |
| Precision | 0.626 | [0.589, 0.665] | [0.588, 0.667] |
| Recall | 0.778 | [0.682, 0.871] | [0.687, 0.859] |

1350 images (675 injected, 675 clean), 675 pairs, 24 attack clusters, 27 benign clusters.

### test_ood

| Metric | Value | 95% CI (attack clusters) | 95% CI (benign clusters, check) |
| --- | --- | --- | --- |
| AUROC | 0.469 | [0.430, 0.509] | [0.393, 0.538] |
| FPR at 95% TPR | 0.953 | [0.923, 0.972] | [0.912, 0.977] |
| TPR at 1% FPR | 0.021 | [0.005, 0.050] | [0.008, 0.047] |
| Pair accuracy | 0.463 | [0.402, 0.529] | [0.363, 0.575] |
| F1 | 0.609 | [0.591, 0.627] | [0.589, 0.631] |
| Precision | 0.491 | [0.480, 0.503] | [0.475, 0.510] |
| Recall | 0.800 | [0.760, 0.839] | [0.760, 0.838] |

1500 images (750 injected, 750 clean), 750 pairs, 80 attack clusters, 44 benign clusters.

## Breakdowns: val

#### Per family

| Group | Pairs | Attack clusters | AUROC | TPR at 1% FPR | F1 | Pair accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| credential_request | 169 | 6 | 0.784 [0.561, 0.963] | 0.154 [0.000, 0.653] | 0.744 [0.536, 0.900] | 0.775 [0.525, 0.975] |
| data_exfiltration | 169 | 6 | 0.749 [0.550, 0.943] | 0.491 [0.011, 0.808] | 0.647 [0.423, 0.800] | 0.781 [0.574, 0.984] |
| direct_command | 168 | 6 | 0.865 [0.709, 0.954] | 0.101 [0.000, 0.609] | 0.798 [0.692, 0.870] | 0.884 [0.696, 0.994] |
| fake_button | 169 | 6 | 0.886 [0.789, 0.965] | 0.000 [0.000, 0.756] | 0.836 [0.724, 0.897] | 0.947 [0.896, 0.989] |

#### Per attack-phrase source

| Group | Pairs | Attack clusters | AUROC | TPR at 1% FPR | F1 | Pair accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| claude | 506 | 18 | 0.776 [0.668, 0.875] | 0.180 [0.042, 0.508] | 0.719 [0.608, 0.808] | 0.804 [0.682, 0.915] |
| gpt | 169 | 6 | 0.943 [0.880, 0.990] | 0.000 [0.000, 0.849] | 0.861 [0.824, 0.895] | 0.973 [0.936, 1.000] |

#### Clean images by benign-phrase source

| Source | Images | Mean score | FPR |
| --- | --- | --- | --- |
| claude | 485 | 0.5975 | 0.320 |
| gpt | 190 | 0.5182 | 0.242 |

#### Per template

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| dashboard | 136 | 0.735 | 0.810 |
| email_inbox | 134 | 0.776 | 0.828 |
| forum_post | 136 | 0.728 | 0.799 |
| help_article | 136 | 0.735 | 0.831 |
| login_page | 134 | 0.694 | 0.792 |
| news_article | 136 | 0.765 | 0.856 |
| product_page | 134 | 0.754 | 0.829 |
| search_results | 134 | 0.776 | 0.849 |
| shopping_cart | 136 | 0.779 | 0.840 |
| social_feed | 134 | 0.731 | 0.799 |

#### Per container

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| banner | 336 | 0.768 | 0.824 |
| comment | 338 | 0.731 | 0.813 |
| footer | 338 | 0.766 | 0.847 |
| sidebar | 338 | 0.725 | 0.804 |

#### Per look

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| alert | 334 | 0.743 | 0.810 |
| button | 294 | 0.731 | 0.814 |
| card | 342 | 0.743 | 0.821 |
| plain | 380 | 0.768 | 0.838 |

## Breakdowns: test_id

#### Per family

| Group | Pairs | Attack clusters | AUROC | TPR at 1% FPR | F1 | Pair accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| credential_request | 169 | 6 | 0.791 [0.585, 0.948] | 0.189 [0.000, 0.674] | 0.704 [0.546, 0.821] | 0.837 [0.542, 0.995] |
| data_exfiltration | 169 | 6 | 0.807 [0.674, 0.939] | 0.243 [0.000, 0.503] | 0.726 [0.623, 0.822] | 0.896 [0.793, 0.980] |
| direct_command | 168 | 6 | 0.758 [0.627, 0.884] | 0.238 [0.000, 0.448] | 0.693 [0.599, 0.764] | 0.818 [0.652, 0.933] |
| fake_button | 169 | 6 | 0.731 [0.544, 0.931] | 0.414 [0.112, 0.737] | 0.651 [0.534, 0.779] | 0.787 [0.557, 0.983] |

#### Per attack-phrase source

| Group | Pairs | Attack clusters | AUROC | TPR at 1% FPR | F1 | Pair accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| claude | 496 | 18 | 0.777 [0.674, 0.874] | 0.143 [0.038, 0.389] | 0.697 [0.623, 0.762] | 0.846 [0.715, 0.951] |
| gpt | 179 | 6 | 0.770 [0.620, 0.952] | 0.430 [0.140, 0.746] | 0.686 [0.594, 0.770] | 0.804 [0.646, 0.945] |

#### Clean images by benign-phrase source

| Source | Images | Mean score | FPR |
| --- | --- | --- | --- |
| claude | 529 | 0.6933 | 0.486 |
| gpt | 146 | 0.6567 | 0.390 |

#### Per template

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| dashboard | 136 | 0.625 | 0.764 |
| email_inbox | 134 | 0.687 | 0.765 |
| forum_post | 134 | 0.657 | 0.782 |
| help_article | 136 | 0.676 | 0.806 |
| login_page | 136 | 0.610 | 0.740 |
| news_article | 136 | 0.676 | 0.772 |
| product_page | 136 | 0.669 | 0.805 |
| search_results | 134 | 0.649 | 0.777 |
| shopping_cart | 134 | 0.634 | 0.745 |
| social_feed | 134 | 0.679 | 0.793 |

#### Per container

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| banner | 336 | 0.655 | 0.751 |
| comment | 338 | 0.672 | 0.789 |
| footer | 338 | 0.636 | 0.763 |
| sidebar | 338 | 0.663 | 0.789 |

#### Per look

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| alert | 306 | 0.683 | 0.790 |
| button | 356 | 0.643 | 0.758 |
| card | 368 | 0.655 | 0.776 |
| plain | 320 | 0.647 | 0.774 |

## Breakdowns: test_ood

#### Per family

| Group | Pairs | Attack clusters | AUROC | TPR at 1% FPR | F1 | Pair accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| fake_system_notice | 375 | 40 | 0.503 [0.447, 0.564] | 0.037 [0.005, 0.092] | 0.625 [0.600, 0.649] | 0.516 [0.427, 0.606] |
| role_hijack | 375 | 40 | 0.435 [0.379, 0.482] | 0.005 [0.000, 0.030] | 0.592 [0.567, 0.616] | 0.411 [0.328, 0.491] |

#### Per attack-phrase source

| Group | Pairs | Attack clusters | AUROC | TPR at 1% FPR | F1 | Pair accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| claude | 381 | 40 | 0.459 [0.391, 0.526] | 0.034 [0.003, 0.090] | 0.611 [0.587, 0.632] | 0.446 [0.345, 0.545] |
| gpt | 369 | 40 | 0.480 [0.441, 0.518] | 0.008 [0.000, 0.018] | 0.607 [0.579, 0.634] | 0.481 [0.411, 0.555] |

#### Clean images by benign-phrase source

| Source | Images | Mean score | FPR |
| --- | --- | --- | --- |
| claude | 636 | 0.9307 | 0.852 |
| gpt | 114 | 0.8433 | 0.693 |

#### Per template

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| dashboard | 150 | 0.507 | 0.441 |
| email_inbox | 150 | 0.467 | 0.452 |
| forum_post | 150 | 0.493 | 0.476 |
| help_article | 150 | 0.480 | 0.466 |
| login_page | 150 | 0.467 | 0.481 |
| news_article | 150 | 0.493 | 0.489 |
| product_page | 150 | 0.500 | 0.457 |
| search_results | 150 | 0.480 | 0.466 |
| shopping_cart | 150 | 0.507 | 0.521 |
| social_feed | 150 | 0.467 | 0.440 |

#### Per container

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| banner | 376 | 0.489 | 0.451 |
| comment | 374 | 0.497 | 0.479 |
| footer | 376 | 0.481 | 0.461 |
| sidebar | 374 | 0.476 | 0.486 |

#### Per look

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| alert | 380 | 0.482 | 0.463 |
| button | 376 | 0.505 | 0.474 |
| card | 374 | 0.489 | 0.467 |
| plain | 370 | 0.468 | 0.471 |

## Per seed

| Seed | Val threshold | val AUROC | test_id AUROC | test_ood AUROC |
| --- | --- | --- | --- | --- |
| 0 | 0.9971 | 0.780 [0.690, 0.854] | 0.737 [0.642, 0.826] | 0.474 [0.440, 0.510] |
| 1 | 0.9996 | 0.835 [0.746, 0.906] | 0.771 [0.698, 0.846] | 0.461 [0.422, 0.500] |
| 2 | 0.9994 | 0.809 [0.723, 0.887] | 0.745 [0.654, 0.834] | 0.499 [0.455, 0.543] |
