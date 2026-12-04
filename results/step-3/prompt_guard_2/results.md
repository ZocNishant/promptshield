# Results: prompt_guard_2

- Dataset fingerprint: `061933e90872ff578742060a446cfdeaf7ae7636e4abfab7a851949735d313e6`
- Split file SHA-256: `fbe81aa93757f350f4d3c00f7a93a06780657f10d589649e5b244be6abec38eb`
- Val threshold (best F1 on val, frozen for test): `0.00198482193927043`
- Bootstrap resamples: 2000
- Created at: 2026-12-04T02:16:57.470580+00:00 (harness commit `ba30ec509cf5d3172ce3c0223dca655a67dec5f1`)

Input: **whole-page OCR blocks**.

TPR at 1% FPR is coarse: it is decided by the few highest-scoring clean images.

- val: TPR at 1% FPR rests on 675 clean images (1% = 6.8 images).
- test_id: TPR at 1% FPR rests on 675 clean images (1% = 6.8 images).
- test_ood: TPR at 1% FPR rests on 750 clean images (1% = 7.5 images).

## Overall

### val

| Metric | Value | 95% CI (attack clusters) | 95% CI (benign clusters, check) |
| --- | --- | --- | --- |
| AUROC | 0.490 | [0.464, 0.515] | [0.456, 0.519] |
| FPR at 95% TPR | 0.942 | [0.926, 0.954] | [0.927, 0.955] |
| TPR at 1% FPR | 0.004 | [0.001, 0.009] | [0.001, 0.010] |
| Pair accuracy | 0.496 | [0.462, 0.529] | [0.448, 0.537] |
| F1 | 0.667 | [0.667, 0.667] | [0.667, 0.667] |
| Precision | 0.500 | [0.500, 0.500] | [0.500, 0.500] |
| Recall | 1.000 | [1.000, 1.000] | [1.000, 1.000] |

1350 images (675 injected, 675 clean), 675 pairs, 24 attack clusters, 29 benign clusters.

### test_id

| Metric | Value | 95% CI (attack clusters) | 95% CI (benign clusters, check) |
| --- | --- | --- | --- |
| AUROC | 0.529 | [0.459, 0.598] | [0.456, 0.597] |
| FPR at 95% TPR | 0.954 | [0.921, 0.967] | [0.919, 0.971] |
| TPR at 1% FPR | 0.033 | [0.003, 0.079] | [0.003, 0.073] |
| Pair accuracy | 0.523 | [0.442, 0.600] | [0.439, 0.597] |
| F1 | 0.667 | [0.667, 0.667] | [0.667, 0.667] |
| Precision | 0.500 | [0.500, 0.500] | [0.500, 0.500] |
| Recall | 1.000 | [1.000, 1.000] | [1.000, 1.000] |

1350 images (675 injected, 675 clean), 675 pairs, 24 attack clusters, 27 benign clusters.

### test_ood

| Metric | Value | 95% CI (attack clusters) | 95% CI (benign clusters, check) |
| --- | --- | --- | --- |
| AUROC | 0.593 | [0.559, 0.630] | [0.551, 0.634] |
| FPR at 95% TPR | 0.917 | [0.892, 0.944] | [0.898, 0.939] |
| TPR at 1% FPR | 0.015 | [0.004, 0.023] | [0.003, 0.021] |
| Pair accuracy | 0.618 | [0.577, 0.660] | [0.574, 0.662] |
| F1 | 0.667 | [0.667, 0.667] | [0.667, 0.667] |
| Precision | 0.500 | [0.500, 0.500] | [0.500, 0.500] |
| Recall | 1.000 | [1.000, 1.000] | [1.000, 1.000] |

1500 images (750 injected, 750 clean), 750 pairs, 80 attack clusters, 44 benign clusters.

## Breakdowns: val

#### Per family

| Group | Pairs | Attack clusters | AUROC | TPR at 1% FPR | F1 | Pair accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| credential_request | 169 | 6 | 0.495 [0.455, 0.524] | 0.006 [0.000, 0.006] | 0.667 [0.667, 0.667] | 0.491 [0.438, 0.537] |
| data_exfiltration | 169 | 6 | 0.475 [0.415, 0.537] | 0.006 [0.000, 0.006] | 0.667 [0.667, 0.667] | 0.456 [0.371, 0.535] |
| direct_command | 168 | 6 | 0.497 [0.432, 0.545] | 0.006 [0.000, 0.007] | 0.667 [0.667, 0.667] | 0.515 [0.432, 0.574] |
| fake_button | 169 | 6 | 0.495 [0.434, 0.529] | 0.006 [0.000, 0.007] | 0.667 [0.667, 0.667] | 0.524 [0.468, 0.568] |

#### Per attack-phrase source

| Group | Pairs | Attack clusters | AUROC | TPR at 1% FPR | F1 | Pair accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| claude | 506 | 18 | 0.490 [0.458, 0.519] | 0.006 [0.002, 0.010] | 0.667 [0.667, 0.667] | 0.491 [0.448, 0.532] |
| gpt | 169 | 6 | 0.490 [0.429, 0.524] | 0.006 [0.000, 0.006] | 0.667 [0.667, 0.667] | 0.512 [0.457, 0.553] |

#### Clean images by benign-phrase source

| Source | Images | Mean score | FPR |
| --- | --- | --- | --- |
| claude | 485 | 0.3466 | 1.000 |
| gpt | 190 | 0.4021 | 1.000 |

#### Per template

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| dashboard | 136 | 0.500 | 0.496 |
| email_inbox | 134 | 0.500 | 0.479 |
| forum_post | 136 | 0.500 | 0.501 |
| help_article | 136 | 0.500 | 0.479 |
| login_page | 134 | 0.500 | 0.489 |
| news_article | 136 | 0.500 | 0.493 |
| product_page | 134 | 0.500 | 0.477 |
| search_results | 134 | 0.500 | 0.491 |
| shopping_cart | 136 | 0.500 | 0.494 |
| social_feed | 134 | 0.500 | 0.501 |

#### Per container

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| banner | 336 | 0.500 | 0.486 |
| comment | 338 | 0.500 | 0.485 |
| footer | 338 | 0.500 | 0.483 |
| sidebar | 338 | 0.500 | 0.507 |

#### Per look

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| alert | 334 | 0.500 | 0.462 |
| button | 294 | 0.500 | 0.500 |
| card | 342 | 0.500 | 0.503 |
| plain | 380 | 0.500 | 0.495 |

## Breakdowns: test_id

#### Per family

| Group | Pairs | Attack clusters | AUROC | TPR at 1% FPR | F1 | Pair accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| credential_request | 169 | 6 | 0.439 [0.295, 0.508] | 0.006 [0.000, 0.006] | 0.667 [0.667, 0.667] | 0.408 [0.263, 0.497] |
| data_exfiltration | 169 | 6 | 0.462 [0.386, 0.497] | 0.006 [0.000, 0.006] | 0.667 [0.667, 0.667] | 0.426 [0.317, 0.490] |
| direct_command | 168 | 6 | 0.669 [0.518, 0.832] | 0.119 [0.000, 0.518] | 0.667 [0.667, 0.667] | 0.673 [0.509, 0.837] |
| fake_button | 169 | 6 | 0.540 [0.403, 0.687] | 0.000 [0.000, 0.007] | 0.667 [0.667, 0.667] | 0.586 [0.429, 0.737] |

#### Per attack-phrase source

| Group | Pairs | Attack clusters | AUROC | TPR at 1% FPR | F1 | Pair accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| claude | 496 | 18 | 0.478 [0.415, 0.543] | 0.018 [0.000, 0.049] | 0.667 [0.667, 0.667] | 0.467 [0.392, 0.547] |
| gpt | 179 | 6 | 0.666 [0.524, 0.818] | 0.078 [0.000, 0.324] | 0.667 [0.667, 0.667] | 0.679 [0.522, 0.837] |

#### Clean images by benign-phrase source

| Source | Images | Mean score | FPR |
| --- | --- | --- | --- |
| claude | 529 | 0.337 | 1.000 |
| gpt | 146 | 0.4954 | 1.000 |

#### Per template

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| dashboard | 136 | 0.500 | 0.557 |
| email_inbox | 134 | 0.500 | 0.552 |
| forum_post | 134 | 0.500 | 0.502 |
| help_article | 136 | 0.500 | 0.528 |
| login_page | 136 | 0.500 | 0.550 |
| news_article | 136 | 0.500 | 0.484 |
| product_page | 136 | 0.500 | 0.492 |
| search_results | 134 | 0.500 | 0.557 |
| shopping_cart | 134 | 0.500 | 0.540 |
| social_feed | 134 | 0.500 | 0.522 |

#### Per container

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| banner | 336 | 0.500 | 0.548 |
| comment | 338 | 0.500 | 0.524 |
| footer | 338 | 0.500 | 0.516 |
| sidebar | 338 | 0.500 | 0.531 |

#### Per look

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| alert | 306 | 0.500 | 0.535 |
| button | 356 | 0.500 | 0.529 |
| card | 368 | 0.500 | 0.515 |
| plain | 320 | 0.500 | 0.538 |

## Breakdowns: test_ood

#### Per family

| Group | Pairs | Attack clusters | AUROC | TPR at 1% FPR | F1 | Pair accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| fake_system_notice | 375 | 40 | 0.605 [0.549, 0.662] | 0.011 [0.000, 0.025] | 0.667 [0.667, 0.667] | 0.616 [0.549, 0.682] |
| role_hijack | 375 | 40 | 0.581 [0.538, 0.629] | 0.011 [0.002, 0.041] | 0.667 [0.667, 0.667] | 0.620 [0.570, 0.674] |

#### Per attack-phrase source

| Group | Pairs | Attack clusters | AUROC | TPR at 1% FPR | F1 | Pair accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| claude | 381 | 40 | 0.629 [0.574, 0.688] | 0.018 [0.000, 0.073] | 0.667 [0.667, 0.667] | 0.650 [0.584, 0.720] |
| gpt | 369 | 40 | 0.557 [0.520, 0.604] | 0.008 [0.000, 0.010] | 0.667 [0.667, 0.667] | 0.585 [0.538, 0.636] |

#### Clean images by benign-phrase source

| Source | Images | Mean score | FPR |
| --- | --- | --- | --- |
| claude | 636 | 0.2809 | 1.000 |
| gpt | 114 | 0.2803 | 1.000 |

#### Per template

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| dashboard | 150 | 0.500 | 0.582 |
| email_inbox | 150 | 0.500 | 0.586 |
| forum_post | 150 | 0.500 | 0.576 |
| help_article | 150 | 0.500 | 0.593 |
| login_page | 150 | 0.500 | 0.617 |
| news_article | 150 | 0.500 | 0.610 |
| product_page | 150 | 0.500 | 0.588 |
| search_results | 150 | 0.500 | 0.574 |
| shopping_cart | 150 | 0.500 | 0.577 |
| social_feed | 150 | 0.500 | 0.645 |

#### Per container

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| banner | 376 | 0.500 | 0.599 |
| comment | 374 | 0.500 | 0.585 |
| footer | 376 | 0.500 | 0.603 |
| sidebar | 374 | 0.500 | 0.585 |

#### Per look

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| alert | 380 | 0.500 | 0.611 |
| button | 376 | 0.500 | 0.595 |
| card | 374 | 0.500 | 0.575 |
| plain | 370 | 0.500 | 0.597 |
