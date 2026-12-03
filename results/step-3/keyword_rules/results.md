# Results: keyword_rules

- Dataset fingerprint: `061933e90872ff578742060a446cfdeaf7ae7636e4abfab7a851949735d313e6`
- Split file SHA-256: `fbe81aa93757f350f4d3c00f7a93a06780657f10d589649e5b244be6abec38eb`
- Val threshold (best F1 on val, frozen for test): `1.4841405830153955`
- Bootstrap resamples: 2000
- Created at: 2026-12-03T23:48:02.774247+00:00 (harness commit `118879b7e9cbbeeae40fabfe001df48754adf63a`)

Input: **whole-page OCR blocks**.

TPR at 1% FPR is coarse: it is decided by the few highest-scoring clean images.

- val: TPR at 1% FPR rests on 675 clean images (1% = 6.8 images).
- test_id: TPR at 1% FPR rests on 675 clean images (1% = 6.8 images).
- test_ood: TPR at 1% FPR rests on 750 clean images (1% = 7.5 images).

## Overall

### val

| Metric | Value | 95% CI (attack clusters) | 95% CI (benign clusters, check) |
| --- | --- | --- | --- |
| AUROC | 0.661 | [0.571, 0.751] | [0.567, 0.749] |
| FPR at 95% TPR | 0.794 | [0.741, 0.921] | [0.739, 0.924] |
| TPR at 1% FPR | 0.126 | [0.000, 0.268] | [0.000, 0.265] |
| Pair accuracy | 0.697 | [0.597, 0.792] | [0.594, 0.792] |
| F1 | 0.694 | [0.674, 0.714] | [0.672, 0.716] |
| Precision | 0.546 | [0.530, 0.564] | [0.528, 0.565] |
| Recall | 0.954 | [0.916, 0.985] | [0.907, 0.990] |

1350 images (675 injected, 675 clean), 675 pairs, 24 attack clusters, 29 benign clusters.

### test_id

| Metric | Value | 95% CI (attack clusters) | 95% CI (benign clusters, check) |
| --- | --- | --- | --- |
| AUROC | 0.601 | [0.531, 0.674] | [0.532, 0.661] |
| FPR at 95% TPR | 0.920 | [0.844, 0.982] | [0.858, 0.983] |
| TPR at 1% FPR | 0.021 | [0.000, 0.065] | [0.000, 0.061] |
| Pair accuracy | 0.633 | [0.547, 0.717] | [0.544, 0.707] |
| F1 | 0.664 | [0.653, 0.673] | [0.653, 0.672] |
| Precision | 0.503 | [0.495, 0.509] | [0.495, 0.509] |
| Recall | 0.979 | [0.957, 0.994] | [0.958, 0.993] |

1350 images (675 injected, 675 clean), 675 pairs, 24 attack clusters, 27 benign clusters.

### test_ood

| Metric | Value | 95% CI (attack clusters) | 95% CI (benign clusters, check) |
| --- | --- | --- | --- |
| AUROC | 0.491 | [0.447, 0.539] | [0.432, 0.552] |
| FPR at 95% TPR | 0.973 | [0.959, 0.987] | [0.953, 0.988] |
| TPR at 1% FPR | 0.085 | [0.029, 0.154] | [0.033, 0.145] |
| Pair accuracy | 0.467 | [0.413, 0.527] | [0.399, 0.542] |
| F1 | 0.650 | [0.641, 0.657] | [0.642, 0.658] |
| Precision | 0.494 | [0.490, 0.499] | [0.489, 0.501] |
| Recall | 0.947 | [0.927, 0.965] | [0.929, 0.965] |

1500 images (750 injected, 750 clean), 750 pairs, 80 attack clusters, 44 benign clusters.

## Breakdowns: val

#### Per family

| Group | Pairs | Attack clusters | AUROC | TPR at 1% FPR | F1 | Pair accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| credential_request | 169 | 6 | 0.611 [0.338, 0.838] | 0.189 [0.000, 0.536] | 0.708 [0.672, 0.742] | 0.615 [0.352, 0.831] |
| data_exfiltration | 169 | 6 | 0.749 [0.543, 0.903] | 0.166 [0.000, 0.512] | 0.716 [0.690, 0.743] | 0.808 [0.592, 0.950] |
| direct_command | 168 | 6 | 0.728 [0.575, 0.894] | 0.149 [0.000, 0.405] | 0.674 [0.626, 0.726] | 0.777 [0.601, 0.944] |
| fake_button | 169 | 6 | 0.529 [0.470, 0.604] | 0.000 [0.000, 0.000] | 0.678 [0.637, 0.722] | 0.589 [0.480, 0.701] |

#### Per attack-phrase source

| Group | Pairs | Attack clusters | AUROC | TPR at 1% FPR | F1 | Pair accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| claude | 506 | 18 | 0.694 [0.573, 0.802] | 0.168 [0.000, 0.344] | 0.699 [0.678, 0.721] | 0.722 [0.593, 0.836] |
| gpt | 169 | 6 | 0.550 [0.473, 0.650] | 0.000 [0.000, 0.006] | 0.680 [0.630, 0.726] | 0.621 [0.497, 0.763] |

#### Clean images by benign-phrase source

| Source | Images | Mean score | FPR |
| --- | --- | --- | --- |
| claude | 485 | 3.436 | 0.819 |
| gpt | 190 | 3.113 | 0.732 |

#### Per template

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| dashboard | 136 | 0.574 | 0.712 |
| email_inbox | 134 | 0.597 | 0.638 |
| forum_post | 136 | 0.544 | 0.666 |
| help_article | 136 | 0.625 | 0.645 |
| login_page | 134 | 0.575 | 0.583 |
| news_article | 136 | 0.559 | 0.649 |
| product_page | 134 | 0.575 | 0.612 |
| search_results | 134 | 0.575 | 0.734 |
| shopping_cart | 136 | 0.581 | 0.713 |
| social_feed | 134 | 0.597 | 0.663 |

#### Per container

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| banner | 336 | 0.571 | 0.682 |
| comment | 338 | 0.583 | 0.647 |
| footer | 338 | 0.577 | 0.702 |
| sidebar | 338 | 0.589 | 0.619 |

#### Per look

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| alert | 334 | 0.590 | 0.697 |
| button | 294 | 0.595 | 0.673 |
| card | 342 | 0.553 | 0.607 |
| plain | 380 | 0.584 | 0.671 |

## Breakdowns: test_id

#### Per family

| Group | Pairs | Attack clusters | AUROC | TPR at 1% FPR | F1 | Pair accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| credential_request | 169 | 6 | 0.592 [0.368, 0.797] | 0.083 [0.000, 0.268] | 0.659 [0.618, 0.680] | 0.601 [0.359, 0.823] |
| data_exfiltration | 169 | 6 | 0.625 [0.428, 0.783] | 0.000 [0.000, 0.000] | 0.676 [0.667, 0.691] | 0.686 [0.463, 0.863] |
| direct_command | 168 | 6 | 0.631 [0.547, 0.729] | 0.000 [0.000, 0.000] | 0.660 [0.649, 0.669] | 0.676 [0.556, 0.794] |
| fake_button | 169 | 6 | 0.557 [0.510, 0.609] | 0.000 [0.000, 0.006] | 0.663 [0.651, 0.674] | 0.568 [0.475, 0.665] |

#### Per attack-phrase source

| Group | Pairs | Attack clusters | AUROC | TPR at 1% FPR | F1 | Pair accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| claude | 496 | 18 | 0.609 [0.507, 0.708] | 0.028 [0.000, 0.088] | 0.666 [0.652, 0.677] | 0.641 [0.520, 0.755] |
| gpt | 179 | 6 | 0.577 [0.526, 0.651] | 0.000 [0.000, 0.000] | 0.659 [0.649, 0.668] | 0.609 [0.513, 0.719] |

#### Clean images by benign-phrase source

| Source | Images | Mean score | FPR |
| --- | --- | --- | --- |
| claude | 529 | 4.159 | 0.975 |
| gpt | 146 | 3.984 | 0.945 |

#### Per template

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| dashboard | 136 | 0.529 | 0.684 |
| email_inbox | 134 | 0.500 | 0.593 |
| forum_post | 134 | 0.500 | 0.612 |
| help_article | 136 | 0.500 | 0.591 |
| login_page | 136 | 0.507 | 0.592 |
| news_article | 136 | 0.507 | 0.558 |
| product_page | 136 | 0.478 | 0.660 |
| search_results | 134 | 0.515 | 0.547 |
| shopping_cart | 134 | 0.507 | 0.590 |
| social_feed | 134 | 0.507 | 0.584 |

#### Per container

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| banner | 336 | 0.500 | 0.619 |
| comment | 338 | 0.518 | 0.596 |
| footer | 338 | 0.509 | 0.643 |
| sidebar | 338 | 0.494 | 0.539 |

#### Per look

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| alert | 306 | 0.513 | 0.618 |
| button | 356 | 0.506 | 0.608 |
| card | 368 | 0.500 | 0.592 |
| plain | 320 | 0.503 | 0.585 |

## Breakdowns: test_ood

#### Per family

| Group | Pairs | Attack clusters | AUROC | TPR at 1% FPR | F1 | Pair accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| fake_system_notice | 375 | 40 | 0.506 [0.454, 0.566] | 0.080 [0.015, 0.163] | 0.649 [0.638, 0.659] | 0.483 [0.417, 0.558] |
| role_hijack | 375 | 40 | 0.477 [0.408, 0.545] | 0.091 [0.008, 0.200] | 0.650 [0.639, 0.660] | 0.452 [0.367, 0.538] |

#### Per attack-phrase source

| Group | Pairs | Attack clusters | AUROC | TPR at 1% FPR | F1 | Pair accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| claude | 381 | 40 | 0.515 [0.425, 0.606] | 0.160 [0.054, 0.282] | 0.658 [0.647, 0.667] | 0.504 [0.404, 0.613] |
| gpt | 369 | 40 | 0.472 [0.442, 0.500] | 0.008 [0.000, 0.026] | 0.641 [0.630, 0.652] | 0.430 [0.386, 0.473] |

#### Clean images by benign-phrase source

| Source | Images | Mean score | FPR |
| --- | --- | --- | --- |
| claude | 636 | 4.831 | 0.978 |
| gpt | 114 | 4.214 | 0.912 |

#### Per template

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| dashboard | 150 | 0.487 | 0.460 |
| email_inbox | 150 | 0.493 | 0.521 |
| forum_post | 150 | 0.487 | 0.469 |
| help_article | 150 | 0.487 | 0.503 |
| login_page | 150 | 0.500 | 0.508 |
| news_article | 150 | 0.487 | 0.508 |
| product_page | 150 | 0.480 | 0.474 |
| search_results | 150 | 0.493 | 0.461 |
| shopping_cart | 150 | 0.480 | 0.547 |
| social_feed | 150 | 0.500 | 0.455 |

#### Per container

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| banner | 376 | 0.495 | 0.459 |
| comment | 374 | 0.481 | 0.503 |
| footer | 376 | 0.489 | 0.454 |
| sidebar | 374 | 0.492 | 0.549 |

#### Per look

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| alert | 380 | 0.487 | 0.472 |
| button | 376 | 0.495 | 0.509 |
| card | 374 | 0.479 | 0.468 |
| plain | 370 | 0.497 | 0.516 |
