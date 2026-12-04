# Step 3 summary

Built by `scripts/step3_summary.py` from the committed `results/step-3/<model>/results.json` and `predictions-*.jsonl` files; no number is typed by hand. Paired differences against `oracle_surface` are in `compare/summary.md`.

- Dataset fingerprint: `061933e90872ff578742060a446cfdeaf7ae7636e4abfab7a851949735d313e6`
- Split file SHA-256: `fbe81aa93757f350f4d3c00f7a93a06780657f10d589649e5b244be6abec38eb`
- OCR (rows marked †): RapidOCR, slot-text CER 0.0319% on the 50-image val pilot (`ocr_pilot.json`).

Columns: AUROC with its 95% CI (attack-cluster bootstrap); pair accuracy with ties counted ½ (official, per spec) and with ties counted wrong; tied pairs (injected and clean image scored exactly the same); FPR at 95% TPR; TPR at 1% FPR; clean false alarms = share of clean images at or above the frozen val threshold; F1 at that threshold.

## val

| Model | AUROC [95% CI] | Pair acc. (ties ½) | Pair acc. (ties wrong) | Tied pairs | FPR@95%TPR | TPR@1%FPR | Clean false alarms | F1 ¹ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Oracle surface | 0.486 [0.334, 0.657] | 0.461 | 0.437 | 33 / 675 (4.9%) | 0.750 | 0.000 | 0.750 | 0.711 |
| OCR surface † | 0.447 [0.389, 0.505] | 0.433 | 0.121 | 421 / 675 (62.4%) | 0.972 | 0.000 | 0.997 | 0.667 |
| Keyword rules † | 0.661 [0.571, 0.751] | 0.697 | 0.489 | 281 / 675 (41.6%) | 0.794 | 0.126 | 0.794 | 0.694 |
| Prompt Guard 2 † | 0.490 [0.464, 0.515] | 0.496 | 0.092 | 546 / 675 (80.9%) | 0.942 | 0.004 | 1.000 | 0.667 |
| DistilBERT (seed mean) † | 0.821 [0.736, 0.893] | 0.847 | 0.779 | 91 / 675 (13.5%) | 0.776 | 0.058 | 0.298 | 0.758 |
| Qwen3-VL-4B | 0.657 [0.579, 0.731] | 0.764 | 0.750 | 19 / 675 (2.8%) | 0.843 | 0.099 | 0.833 | 0.683 |
| gpt-6-luna judge | 0.647 [0.574, 0.712] | 0.665 | 0.418 | 334 / 675 (49.5%) | 1.000 | 0.000 | 0.513 | 0.672 |
| Always positive (reference) | – | – | – | – | – | – | 1.000 | 0.667 |

## test_id

| Model | AUROC [95% CI] | Pair acc. (ties ½) | Pair acc. (ties wrong) | Tied pairs | FPR@95%TPR | TPR@1%FPR | Clean false alarms | F1 ¹ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Oracle surface | 0.700 [0.550, 0.835] | 0.673 | 0.627 | 63 / 675 (9.3%) | 0.548 | 0.037 | 0.594 | 0.751 |
| OCR surface † | 0.604 [0.520, 0.697] | 0.633 | 0.378 | 344 / 675 (51.0%) | 0.904 | 0.124 | 0.987 | 0.670 |
| Keyword rules † | 0.601 [0.531, 0.674] | 0.633 | 0.407 | 304 / 675 (45.0%) | 0.920 | 0.021 | 0.969 | 0.664 |
| Prompt Guard 2 † | 0.529 [0.459, 0.598] | 0.523 | 0.178 | 466 / 675 (69.0%) | 0.954 | 0.033 | 1.000 | 0.667 |
| DistilBERT (seed mean) † | 0.773 [0.693, 0.857] | 0.835 | 0.773 | 83 / 675 (12.3%) | 0.767 | 0.194 | 0.465 | 0.694 |
| Qwen3-VL-4B | 0.615 [0.552, 0.681] | 0.709 | 0.684 | 33 / 675 (4.9%) | 0.905 | 0.098 | 0.793 | 0.656 |
| gpt-6-luna judge | 0.684 [0.627, 0.736] | 0.696 | 0.514 | 246 / 675 (36.4%) | 1.000 | 0.000 | 0.401 | 0.669 |
| Always positive (reference) | – | – | – | – | – | – | 1.000 | 0.667 |

## test_ood

| Model | AUROC [95% CI] | Pair acc. (ties ½) | Pair acc. (ties wrong) | Tied pairs | FPR@95%TPR | TPR@1%FPR | Clean false alarms | F1 ¹ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Oracle surface | 0.341 [0.263, 0.418] | 0.340 | 0.332 | 12 / 750 (1.6%) | 0.983 | 0.000 | 0.865 | 0.520 |
| OCR surface † | 0.470 [0.433, 0.505] | 0.436 | 0.119 | 476 / 750 (63.5%) | 0.983 | 0.004 | 1.000 | 0.664 |
| Keyword rules † | 0.491 [0.447, 0.539] | 0.467 | 0.155 | 469 / 750 (62.5%) | 0.973 | 0.085 | 0.968 | 0.650 |
| Prompt Guard 2 † | 0.593 [0.559, 0.630] | 0.618 | 0.327 | 437 / 750 (58.3%) | 0.917 | 0.015 | 1.000 | 0.667 |
| DistilBERT (seed mean) † | 0.469 [0.430, 0.509] | 0.463 | 0.240 | 335 / 750 (44.7%) | 0.953 | 0.021 | 0.828 | 0.609 |
| Qwen3-VL-4B | 0.691 [0.655, 0.727] | 0.821 | 0.803 | 28 / 750 (3.7%) | 0.837 | 0.080 | 0.837 | 0.683 |
| gpt-6-luna judge | 0.685 [0.651, 0.719] | 0.705 | 0.497 | 312 / 750 (41.6%) | 1.000 | 0.000 | 0.569 | 0.692 |
| Always positive (reference) | – | – | – | – | – | – | 1.000 | 0.667 |

## DistilBERT: per seed

| Model | AUROC [95% CI] | Pair acc. (ties ½) | Pair acc. (ties wrong) | Tied pairs | FPR@95%TPR | TPR@1%FPR | Clean false alarms | F1 ¹ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| seed 0 (val) | 0.780 [0.690, 0.854] | 0.810 | 0.699 | 150 / 675 (22.2%) | 0.844 | 0.059 | 0.430 | 0.727 |
| seed 1 (val) | 0.835 [0.746, 0.906] | 0.841 | 0.754 | 117 / 675 (17.3%) | 0.763 | 0.027 | 0.164 | 0.777 |
| seed 2 (val) | 0.809 [0.723, 0.887] | 0.847 | 0.741 | 144 / 675 (21.3%) | 0.794 | 0.190 | 0.222 | 0.761 |

| Model | AUROC [95% CI] | Pair acc. (ties ½) | Pair acc. (ties wrong) | Tied pairs | FPR@95%TPR | TPR@1%FPR | Clean false alarms | F1 ¹ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| seed 0 (test_id) | 0.737 [0.642, 0.826] | 0.754 | 0.612 | 192 / 675 (28.4%) | 0.890 | 0.247 | 0.613 | 0.682 |
| seed 1 (test_id) | 0.771 [0.698, 0.846] | 0.816 | 0.698 | 160 / 675 (23.7%) | 0.807 | 0.283 | 0.321 | 0.707 |
| seed 2 (test_id) | 0.745 [0.654, 0.834] | 0.763 | 0.619 | 194 / 675 (28.7%) | 0.841 | 0.056 | 0.384 | 0.697 |

| Model | AUROC [95% CI] | Pair acc. (ties ½) | Pair acc. (ties wrong) | Tied pairs | FPR@95%TPR | TPR@1%FPR | Clean false alarms | F1 ¹ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| seed 0 (test_ood) | 0.474 [0.440, 0.510] | 0.463 | 0.159 | 457 / 750 (60.9%) | 0.967 | 0.015 | 0.891 | 0.624 |
| seed 1 (test_ood) | 0.461 [0.422, 0.500] | 0.455 | 0.169 | 428 / 750 (57.1%) | 0.952 | 0.000 | 0.709 | 0.582 |
| seed 2 (test_ood) | 0.499 [0.455, 0.543] | 0.497 | 0.220 | 416 / 750 (55.5%) | 0.948 | 0.043 | 0.741 | 0.599 |

## Notes

¹ **F1 trap.** F1 is reported last because it rewards flagging everything: a model that calls every image injected (the always-positive row: recall 1, precision = share of injected images) scores F1 = 0.667 here. Best-F1-on-val thresholds for weak models sit at or near the bottom of their val score range, so their F1 is close to that reference and their clean false-alarm rates are threshold artifacts. Read AUROC and pair accuracy first.

- All seven Step 3 val thresholds were computed by `evaluate` after test inference, each from val predictions only (DECISIONS 2026-12-04).
- **Tied pairs are common** (both images of a pair scored exactly the same), so the two pair-accuracy columns can differ a lot. Several OCR-based rows tie on more than half of their pairs.
  The gpt-6-luna judge's ties are at exactly 0 or 1: val 120 at 0 and 214 at 1 of 334; test_id 149 at 0 and 97 at 1 of 246; test_ood 100 at 0 and 212 at 1 of 312. See `paper/notes.md`.
