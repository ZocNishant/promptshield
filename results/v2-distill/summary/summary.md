# v2 distillation, Stage A: test results and verdicts

Pre-test lock `e12c665ed0745fe641d74b5016a6ec8dbf52d8cd191aef29e9b052a43a10ea63`. Family **Stage A** (Holm, m = 2), status **confirmatory**. 2,000 attack-cluster resamples.

## Verdicts (test_ood, per-seed-mean AUROC, matched seeds)

| Comparison | Seeds | Δ [95% CI, unadjusted] | p | p (Holm) | AUROC_X [95% CI] | test_id X vs H | Verdict |
|---|---|---|---|---|---|---|---|
| `soft` vs `hard` (primary) | 0, 1, 2 | +0.055 [-0.008, +0.119] | 0.0850 | 0.0850 | 0.555 [0.520, 0.592] | 0.452 vs 0.612 | **Doesn't transfer (confirmatory)** |
| `both` vs `hard` (secondary) | 0, 1, 2 | +0.040 [+0.005, +0.076] | 0.0305 | 0.0610 | 0.540 [0.501, 0.578] | 0.523 vs 0.612 | **Doesn't transfer (confirmatory)** |

## Per arm (per-seed mean at each seed's frozen point)

| Arm | Split | AUROC | FPR at 95% TPR | TPR at t | Clean false alarms at t | Slot sel., injected |
|---|---|---|---|---|---|---|
| `hard` | val | 0.602 [0.527, 0.685] | 0.893 [0.837, 0.929] | 0.172 [0.070, 0.301] | 0.049 [0.037, 0.062] | 0.455 [0.343, 0.582] |
| `hard` | test_id | 0.612 [0.559, 0.670] | 0.911 [0.863, 0.935] | 0.078 [0.033, 0.138] | 0.028 [0.017, 0.043] | 0.467 [0.376, 0.569] |
| `hard` | test_ood | 0.500 [0.452, 0.550] | 0.965 [0.948, 0.974] | 0.174 [0.126, 0.235] | 0.132 [0.095, 0.179] | 0.246 [0.181, 0.316] |
| `soft` | val | 0.486 [0.429, 0.529] | 0.953 [0.938, 0.961] | 0.040 [0.027, 0.054] | 0.049 [0.029, 0.074] | 0.275 [0.242, 0.306] |
| `soft` | test_id | 0.452 [0.402, 0.500] | 0.961 [0.940, 0.973] | 0.029 [0.019, 0.039] | 0.037 [0.022, 0.059] | 0.275 [0.247, 0.305] |
| `soft` | test_ood | 0.555 [0.520, 0.592] | 0.939 [0.922, 0.950] | 0.019 [0.005, 0.035] | 0.001 [0.000, 0.003] | 0.236 [0.206, 0.271] |
| `both` | val | 0.559 [0.501, 0.611] | 0.924 [0.902, 0.944] | 0.101 [0.051, 0.162] | 0.049 [0.030, 0.073] | 0.397 [0.317, 0.487] |
| `both` | test_id | 0.523 [0.487, 0.561] | 0.932 [0.909, 0.950] | 0.060 [0.037, 0.089] | 0.045 [0.033, 0.063] | 0.361 [0.294, 0.434] |
| `both` | test_ood | 0.540 [0.501, 0.578] | 0.948 [0.926, 0.960] | 0.056 [0.037, 0.079] | 0.021 [0.011, 0.032] | 0.316 [0.262, 0.373] |

## Per held-out family (test_ood AUROC; no verdict)

| Model | fake_system_notice | role_hijack |
|---|---|---|
| `hard` | 0.513 [0.462, 0.565] | 0.488 [0.408, 0.570] |
| `soft` | 0.502 [0.470, 0.540] | 0.604 [0.550, 0.668] |
| `both` | 0.513 [0.467, 0.562] | 0.566 [0.510, 0.622] |
| teacher (Qwen3-VL-4B) | 0.611 [0.568, 0.656] | 0.768 [0.722, 0.815] |
| Δ `soft` − `hard` | -0.011 [-0.067, +0.044] | +0.116 [+0.009, +0.231] |
| Δ `both` − `hard` | -0.000 [-0.035, +0.034] | +0.078 [+0.021, +0.141] |

## Descriptive only

- Teacher test_ood AUROC 0.691; teacher train AUROC 0.6165 (DECISIONS 2026-12-17).
- FGR on test_ood: `soft` +0.288, `both` +0.208.
- `hard` vs the committed v1 lean ResNet-50 (with hinge), AUROC: val 0.602 vs 0.608; test_id 0.612 vs 0.612; test_ood 0.500 vs 0.467.
- Label-smoothing control: not run (soft-shuffled not in the seed plan; DECISIONS #69).

## Latency (batch 1, same GPU, same session)

GPU: NVIDIA A100-SXM4-40GB. Student p50 45.5 ms, p90 47.5, mean 45.6 (PNG read to score). Teacher **time to first token** p50 148.3 ms, p90 149.7, mean 148.3 (PNG read to the first answer token; one `generate` step, not the Step 3 scoring path). Ratio (teacher time to first token p50 / student p50) 3.3×. Target (≤ 50 ms and ≤ 1/10 of the teacher's time to first token): **not met**.
