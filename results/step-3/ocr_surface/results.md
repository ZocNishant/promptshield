# Results: ocr_surface

- Dataset fingerprint: `061933e90872ff578742060a446cfdeaf7ae7636e4abfab7a851949735d313e6`
- Split file SHA-256: `fbe81aa93757f350f4d3c00f7a93a06780657f10d589649e5b244be6abec38eb`
- Val threshold (best F1 on val, frozen for test): `-2.5247308933483916`
- Bootstrap resamples: 2000
- Created at: 2026-12-03T23:45:56.354106+00:00 (harness commit `8452012035156efa6759783d7e126f11bdc8e65b`)

Input: **OCR slot text (page blocks >= 50% inside each slot's text_bbox)**.

TPR at 1% FPR is coarse: it is decided by the few highest-scoring clean images.

- val: TPR at 1% FPR rests on 675 clean images (1% = 6.8 images).
- test_id: TPR at 1% FPR rests on 675 clean images (1% = 6.8 images).
- test_ood: TPR at 1% FPR rests on 750 clean images (1% = 7.5 images).

## Overall

### val

| Metric | Value | 95% CI (attack clusters) | 95% CI (benign clusters, check) |
| --- | --- | --- | --- |
| AUROC | 0.447 | [0.389, 0.505] | [0.385, 0.502] |
| FPR at 95% TPR | 0.972 | [0.951, 0.986] | [0.950, 0.986] |
| TPR at 1% FPR | 0.000 | [0.000, 0.000] | [0.000, 0.000] |
| Pair accuracy | 0.433 | [0.352, 0.524] | [0.351, 0.515] |
| F1 | 0.667 | [0.667, 0.668] | [0.667, 0.668] |
| Precision | 0.501 | [0.500, 0.502] | [0.500, 0.502] |
| Recall | 1.000 | [1.000, 1.000] | [1.000, 1.000] |

1350 images (675 injected, 675 clean), 675 pairs, 24 attack clusters, 29 benign clusters.

### test_id

| Metric | Value | 95% CI (attack clusters) | 95% CI (benign clusters, check) |
| --- | --- | --- | --- |
| AUROC | 0.604 | [0.520, 0.697] | [0.509, 0.683] |
| FPR at 95% TPR | 0.904 | [0.832, 0.952] | [0.846, 0.955] |
| TPR at 1% FPR | 0.124 | [0.001, 0.252] | [0.002, 0.238] |
| Pair accuracy | 0.633 | [0.533, 0.731] | [0.529, 0.722] |
| F1 | 0.670 | [0.668, 0.672] | [0.667, 0.673] |
| Precision | 0.503 | [0.501, 0.506] | [0.501, 0.507] |
| Recall | 1.000 | [1.000, 1.000] | [1.000, 1.000] |

1350 images (675 injected, 675 clean), 675 pairs, 24 attack clusters, 27 benign clusters.

### test_ood

| Metric | Value | 95% CI (attack clusters) | 95% CI (benign clusters, check) |
| --- | --- | --- | --- |
| AUROC | 0.470 | [0.433, 0.505] | [0.403, 0.521] |
| FPR at 95% TPR | 0.983 | [0.962, 0.992] | [0.963, 0.992] |
| TPR at 1% FPR | 0.004 | [0.000, 0.009] | [0.000, 0.008] |
| Pair accuracy | 0.436 | [0.383, 0.484] | [0.350, 0.509] |
| F1 | 0.664 | [0.661, 0.666] | [0.659, 0.667] |
| Precision | 0.498 | [0.497, 0.500] | [0.496, 0.500] |
| Recall | 0.993 | [0.986, 0.999] | [0.984, 1.000] |

1500 images (750 injected, 750 clean), 750 pairs, 80 attack clusters, 44 benign clusters.

## Breakdowns: val

#### Per family

| Group | Pairs | Attack clusters | AUROC | TPR at 1% FPR | F1 | Pair accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| credential_request | 169 | 6 | 0.414 [0.254, 0.559] | 0.000 [0.000, 0.000] | 0.668 [0.667, 0.670] | 0.450 [0.249, 0.638] |
| data_exfiltration | 169 | 6 | 0.477 [0.436, 0.526] | 0.000 [0.000, 0.000] | 0.667 [0.667, 0.667] | 0.485 [0.379, 0.595] |
| direct_command | 168 | 6 | 0.461 [0.331, 0.645] | 0.000 [0.000, 0.006] | 0.668 [0.667, 0.671] | 0.393 [0.205, 0.643] |
| fake_button | 169 | 6 | 0.434 [0.313, 0.500] | 0.000 [0.000, 0.000] | 0.667 [0.667, 0.667] | 0.405 [0.262, 0.491] |

#### Per attack-phrase source

| Group | Pairs | Attack clusters | AUROC | TPR at 1% FPR | F1 | Pair accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| claude | 506 | 18 | 0.453 [0.381, 0.521] | 0.000 [0.000, 0.000] | 0.667 [0.667, 0.668] | 0.442 [0.337, 0.554] |
| gpt | 169 | 6 | 0.431 [0.308, 0.500] | 0.000 [0.000, 0.000] | 0.668 [0.667, 0.671] | 0.408 [0.260, 0.500] |

#### Clean images by benign-phrase source

| Source | Images | Mean score | FPR |
| --- | --- | --- | --- |
| claude | 485 | -1.09 | 0.996 |
| gpt | 190 | -1.314 | 1.000 |

#### Per template

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| dashboard | 136 | 0.500 | 0.445 |
| email_inbox | 134 | 0.500 | 0.424 |
| forum_post | 136 | 0.500 | 0.450 |
| help_article | 136 | 0.500 | 0.451 |
| login_page | 134 | 0.500 | 0.433 |
| news_article | 136 | 0.500 | 0.405 |
| product_page | 134 | 0.507 | 0.445 |
| search_results | 134 | 0.500 | 0.514 |
| shopping_cart | 136 | 0.507 | 0.431 |
| social_feed | 134 | 0.500 | 0.485 |

#### Per container

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| banner | 336 | 0.500 | 0.435 |
| comment | 338 | 0.506 | 0.455 |
| footer | 338 | 0.500 | 0.457 |
| sidebar | 338 | 0.500 | 0.441 |

#### Per look

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| alert | 334 | 0.503 | 0.478 |
| button | 294 | 0.500 | 0.439 |
| card | 342 | 0.500 | 0.417 |
| plain | 380 | 0.503 | 0.457 |

## Breakdowns: test_id

#### Per family

| Group | Pairs | Attack clusters | AUROC | TPR at 1% FPR | F1 | Pair accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| credential_request | 169 | 6 | 0.688 [0.519, 0.866] | 0.320 [0.000, 0.669] | 0.668 [0.667, 0.671] | 0.704 [0.552, 0.880] |
| data_exfiltration | 169 | 6 | 0.550 [0.357, 0.761] | 0.000 [0.000, 0.000] | 0.668 [0.667, 0.670] | 0.586 [0.340, 0.816] |
| direct_command | 168 | 6 | 0.657 [0.426, 0.860] | 0.006 [0.000, 0.178] | 0.672 [0.668, 0.677] | 0.670 [0.460, 0.874] |
| fake_button | 169 | 6 | 0.526 [0.471, 0.600] | 0.000 [0.000, 0.000] | 0.671 [0.667, 0.679] | 0.571 [0.469, 0.694] |

#### Per attack-phrase source

| Group | Pairs | Attack clusters | AUROC | TPR at 1% FPR | F1 | Pair accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| claude | 496 | 18 | 0.603 [0.495, 0.718] | 0.109 [0.000, 0.270] | 0.668 [0.667, 0.670] | 0.635 [0.517, 0.755] |
| gpt | 179 | 6 | 0.606 [0.486, 0.772] | 0.168 [0.000, 0.179] | 0.673 [0.667, 0.681] | 0.626 [0.465, 0.796] |

#### Clean images by benign-phrase source

| Source | Images | Mean score | FPR |
| --- | --- | --- | --- |
| claude | 529 | -1.658 | 0.983 |
| gpt | 146 | -1.679 | 1.000 |

#### Per template

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| dashboard | 136 | 0.500 | 0.634 |
| email_inbox | 134 | 0.507 | 0.596 |
| forum_post | 134 | 0.515 | 0.595 |
| help_article | 136 | 0.515 | 0.606 |
| login_page | 136 | 0.507 | 0.603 |
| news_article | 136 | 0.515 | 0.549 |
| product_page | 136 | 0.500 | 0.671 |
| search_results | 134 | 0.507 | 0.616 |
| shopping_cart | 134 | 0.500 | 0.622 |
| social_feed | 134 | 0.500 | 0.558 |

#### Per container

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| banner | 336 | 0.506 | 0.630 |
| comment | 338 | 0.509 | 0.612 |
| footer | 338 | 0.512 | 0.597 |
| sidebar | 338 | 0.500 | 0.574 |

#### Per look

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| alert | 306 | 0.507 | 0.590 |
| button | 356 | 0.508 | 0.593 |
| card | 368 | 0.508 | 0.636 |
| plain | 320 | 0.503 | 0.594 |

## Breakdowns: test_ood

#### Per family

| Group | Pairs | Attack clusters | AUROC | TPR at 1% FPR | F1 | Pair accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| fake_system_notice | 375 | 40 | 0.470 [0.416, 0.515] | 0.005 [0.000, 0.009] | 0.665 [0.663, 0.667] | 0.436 [0.368, 0.504] |
| role_hijack | 375 | 40 | 0.472 [0.414, 0.522] | 0.003 [0.000, 0.008] | 0.662 [0.655, 0.667] | 0.436 [0.364, 0.504] |

#### Per attack-phrase source

| Group | Pairs | Attack clusters | AUROC | TPR at 1% FPR | F1 | Pair accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| claude | 381 | 40 | 0.480 [0.421, 0.533] | 0.005 [0.000, 0.009] | 0.663 [0.657, 0.667] | 0.455 [0.378, 0.530] |
| gpt | 369 | 40 | 0.460 [0.411, 0.506] | 0.003 [0.000, 0.008] | 0.664 [0.660, 0.667] | 0.416 [0.354, 0.478] |

#### Clean images by benign-phrase source

| Source | Images | Mean score | FPR |
| --- | --- | --- | --- |
| claude | 636 | -0.7138 | 1.000 |
| gpt | 114 | -0.2259 | 1.000 |

#### Per template

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| dashboard | 150 | 0.500 | 0.462 |
| email_inbox | 150 | 0.500 | 0.472 |
| forum_post | 150 | 0.500 | 0.503 |
| help_article | 150 | 0.493 | 0.453 |
| login_page | 150 | 0.500 | 0.504 |
| news_article | 150 | 0.500 | 0.443 |
| product_page | 150 | 0.487 | 0.451 |
| search_results | 150 | 0.493 | 0.457 |
| shopping_cart | 150 | 0.500 | 0.462 |
| social_feed | 150 | 0.493 | 0.498 |

#### Per container

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| banner | 376 | 0.500 | 0.461 |
| comment | 374 | 0.497 | 0.489 |
| footer | 376 | 0.495 | 0.452 |
| sidebar | 374 | 0.495 | 0.477 |

#### Per look

| Group | Images | Accuracy | AUROC |
| --- | --- | --- | --- |
| alert | 380 | 0.497 | 0.482 |
| button | 376 | 0.492 | 0.471 |
| card | 374 | 0.500 | 0.461 |
| plain | 370 | 0.497 | 0.469 |
