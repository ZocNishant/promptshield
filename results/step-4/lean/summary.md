# Step 4 comparison

Threshold rule `val_clean_fpr<=0.05`. Differences are A − B of the per-seed-mean AUROC on matched seeds; CIs are unadjusted 95% percentile intervals; p is the approximate centred bootstrap p.

## Models (test_ood AUROC)

| Model | Kind | Seeds | Per-seed mean [95% CI] | Ensemble [95% CI] |
| --- | --- | --- | --- | --- |
| resnet50 | single | — | 0.467 [0.426, 0.509] | — |
| deit_s16 | single | — | 0.485 [0.456, 0.513] | — |
| mambavision_t | single | — | 0.483 [0.443, 0.526] | — |
| resnet50_kan | single | — | 0.474 [0.434, 0.514] | — |
| resnet50_mlp | single | — | 0.510 [0.484, 0.537] | — |
| siglip_b16 | single | — | 0.511 [0.488, 0.534] | — |
| oracle_surface (threshold rule chosen post hoc for baselines) | single | — | 0.341 [0.263, 0.418] | — |
| ocr_surface (threshold rule chosen post hoc for baselines) | single | — | 0.470 [0.433, 0.505] | — |
| keyword_rules (threshold rule chosen post hoc for baselines) | single | — | 0.491 [0.447, 0.539] | — |
| prompt_guard_2 (threshold rule chosen post hoc for baselines) | single | — | 0.593 [0.559, 0.630] | — |
| distilbert (threshold rule chosen post hoc for baselines) | seeded_file | 0, 1, 2 | 0.478 [0.442, 0.516] | 0.469 [0.430, 0.509] |
| qwen3_vl_4b (threshold rule chosen post hoc for baselines) | single | — | 0.691 [0.655, 0.727] | — |
| gpt_6_luna_judge (threshold rule chosen post hoc for baselines) | single | — | 0.685 [0.651, 0.719] | — |

## Family backbone (exploratory)

**exploratory:** Lock 2 chain not verified (lock checks: PR 4d-locks); no Holm p and no 'beats'.

| A | B | Split | Seeds | A − B [95% CI], p | Holm p | Beats |
| --- | --- | --- | --- | --- | --- | --- |
| resnet50 | deit_s16 | val |  | +0.077 [+0.011, +0.144], p = 0.0245 | — | — |
| resnet50 | deit_s16 | test_id |  | +0.039 [-0.010, +0.086], p = 0.1149 | — | — |
| resnet50 | deit_s16 | test_ood |  | -0.019 [-0.055, +0.018], p = 0.3123 | — | — |
| resnet50 | mambavision_t | val |  | -0.009 [-0.060, +0.040], p = 0.7096 | — | — |
| resnet50 | mambavision_t | test_id |  | +0.012 [-0.054, +0.070], p = 0.7261 | — | — |
| resnet50 | mambavision_t | test_ood |  | -0.016 [-0.049, +0.013], p = 0.3238 | — | — |
| deit_s16 | mambavision_t | val |  | -0.086 [-0.167, -0.014], p = 0.0235 | — | — |
| deit_s16 | mambavision_t | test_id |  | -0.027 [-0.085, +0.030], p = 0.3413 | — | — |
| deit_s16 | mambavision_t | test_ood |  | +0.003 [-0.040, +0.044], p = 0.8881 | — | — |

## Family head (exploratory)

**exploratory:** Lock 2 chain not verified (lock checks: PR 4d-locks); no Holm p and no 'beats'.

| A | B | Split | Seeds | A − B [95% CI], p | Holm p | Beats |
| --- | --- | --- | --- | --- | --- | --- |
| resnet50_kan | resnet50_mlp | val |  | +0.028 [-0.022, +0.081], p = 0.2809 | — | — |
| resnet50_kan | resnet50_mlp | test_id |  | +0.005 [-0.055, +0.063], p = 0.8786 | — | — |
| resnet50_kan | resnet50_mlp | test_ood |  | -0.036 [-0.069, -0.007], p = 0.0185 | — | — |

## Family pretraining (exploratory)

**exploratory:** Lock 2 chain not verified (lock checks: PR 4d-locks); no Holm p and no 'beats'.

| A | B | Split | Seeds | A − B [95% CI], p | Holm p | Beats |
| --- | --- | --- | --- | --- | --- | --- |
| siglip_b16 | deit_s16 | val |  | -0.020 [-0.043, +0.003], p = 0.0980 | — | — |
| siglip_b16 | deit_s16 | test_id |  | -0.031 [-0.054, -0.005], p = 0.0155 | — | — |
| siglip_b16 | deit_s16 | test_ood |  | +0.025 [+0.005, +0.046], p = 0.0140 | — | — |

## Descriptive pairs (in no Holm family)

| A | B | Split | A − B [95% CI], p |
| --- | --- | --- | --- |
| resnet50 | oracle_surface | val | +0.122 [-0.026, +0.263], p = 0.0905 |
| resnet50 | oracle_surface | test_id | -0.087 [-0.243, +0.071], p = 0.2954 |
| resnet50 | oracle_surface | test_ood | +0.125 [+0.052, +0.198], p = 0.0015 |
| resnet50 | ocr_surface | val | +0.161 [+0.102, +0.219], p = 0.0005 |
| resnet50 | ocr_surface | test_id | +0.009 [-0.093, +0.104], p = 0.8686 |
| resnet50 | ocr_surface | test_ood | -0.003 [-0.044, +0.040], p = 0.8871 |
| resnet50 | keyword_rules | val | -0.053 [-0.124, +0.015], p = 0.1439 |
| resnet50 | keyword_rules | test_id | +0.011 [-0.071, +0.095], p = 0.7921 |
| resnet50 | keyword_rules | test_ood | -0.025 [-0.077, +0.020], p = 0.3218 |
| resnet50 | distilbert | val | -0.200 [-0.284, -0.102], p = 0.0005 |
| resnet50 | distilbert | test_id | -0.139 [-0.231, -0.039], p = 0.0045 |
| resnet50 | distilbert | test_ood | -0.011 [-0.046, +0.024], p = 0.5607 |
| resnet50 | prompt_guard_2 | val | +0.118 [+0.045, +0.192], p = 0.0025 |
| resnet50 | prompt_guard_2 | test_id | +0.083 [-0.018, +0.184], p = 0.1064 |
| resnet50 | prompt_guard_2 | test_ood | -0.126 [-0.182, -0.070], p = 0.0005 |
| resnet50 | qwen3_vl_4b | val | -0.048 [-0.149, +0.054], p = 0.3313 |
| resnet50 | qwen3_vl_4b | test_id | -0.003 [-0.103, +0.103], p = 0.9635 |
| resnet50 | qwen3_vl_4b | test_ood | -0.225 [-0.282, -0.160], p = 0.0005 |
| resnet50 | gpt_6_luna_judge | val | -0.038 [-0.134, +0.063], p = 0.4203 |
| resnet50 | gpt_6_luna_judge | test_id | -0.072 [-0.142, +0.002], p = 0.0515 |
| resnet50 | gpt_6_luna_judge | test_ood | -0.218 [-0.264, -0.172], p = 0.0005 |
| deit_s16 | oracle_surface | val | +0.045 [-0.113, +0.190], p = 0.5602 |
| deit_s16 | oracle_surface | test_id | -0.126 [-0.273, +0.022], p = 0.1044 |
| deit_s16 | oracle_surface | test_ood | +0.144 [+0.062, +0.228], p = 0.0010 |
| deit_s16 | ocr_surface | val | +0.084 [+0.024, +0.139], p = 0.0090 |
| deit_s16 | ocr_surface | test_id | -0.030 [-0.128, +0.057], p = 0.5327 |
| deit_s16 | ocr_surface | test_ood | +0.015 [-0.027, +0.062], p = 0.5092 |
| deit_s16 | keyword_rules | val | -0.130 [-0.209, -0.045], p = 0.0010 |
| deit_s16 | keyword_rules | test_id | -0.028 [-0.100, +0.046], p = 0.4858 |
| deit_s16 | keyword_rules | test_ood | -0.006 [-0.052, +0.040], p = 0.8051 |
| deit_s16 | distilbert | val | -0.277 [-0.361, -0.176], p = 0.0005 |
| deit_s16 | distilbert | test_id | -0.178 [-0.282, -0.071], p = 0.0025 |
| deit_s16 | distilbert | test_ood | +0.008 [-0.021, +0.038], p = 0.6162 |
| deit_s16 | prompt_guard_2 | val | +0.041 [-0.006, +0.090], p = 0.1004 |
| deit_s16 | prompt_guard_2 | test_id | +0.044 [-0.034, +0.118], p = 0.2584 |
| deit_s16 | prompt_guard_2 | test_ood | -0.108 [-0.153, -0.064], p = 0.0005 |
| deit_s16 | qwen3_vl_4b | val | -0.125 [-0.209, -0.036], p = 0.0045 |
| deit_s16 | qwen3_vl_4b | test_id | -0.042 [-0.127, +0.038], p = 0.3248 |
| deit_s16 | qwen3_vl_4b | test_ood | -0.206 [-0.257, -0.157], p = 0.0005 |
| deit_s16 | gpt_6_luna_judge | val | -0.115 [-0.197, -0.022], p = 0.0110 |
| deit_s16 | gpt_6_luna_judge | test_id | -0.111 [-0.174, -0.048], p = 0.0010 |
| deit_s16 | gpt_6_luna_judge | test_ood | -0.200 [-0.241, -0.155], p = 0.0005 |
| mambavision_t | oracle_surface | val | +0.131 [-0.008, +0.266], p = 0.0650 |
| mambavision_t | oracle_surface | test_id | -0.099 [-0.235, +0.050], p = 0.1849 |
| mambavision_t | oracle_surface | test_ood | +0.141 [+0.059, +0.217], p = 0.0010 |
| mambavision_t | ocr_surface | val | +0.171 [+0.098, +0.248], p = 0.0005 |
| mambavision_t | ocr_surface | test_id | -0.003 [-0.090, +0.076], p = 0.9440 |
| mambavision_t | ocr_surface | test_ood | +0.012 [-0.037, +0.066], p = 0.6197 |
| mambavision_t | keyword_rules | val | -0.043 [-0.107, +0.028], p = 0.2139 |
| mambavision_t | keyword_rules | test_id | -0.000 [-0.054, +0.065], p = 0.9915 |
| mambavision_t | keyword_rules | test_ood | -0.009 [-0.049, +0.028], p = 0.6467 |
| mambavision_t | distilbert | val | -0.190 [-0.270, -0.102], p = 0.0005 |
| mambavision_t | distilbert | test_id | -0.150 [-0.233, -0.067], p = 0.0010 |
| mambavision_t | distilbert | test_ood | +0.005 [-0.032, +0.041], p = 0.7931 |
| mambavision_t | prompt_guard_2 | val | +0.128 [+0.057, +0.202], p = 0.0010 |
| mambavision_t | prompt_guard_2 | test_id | +0.072 [-0.013, +0.159], p = 0.1099 |
| mambavision_t | prompt_guard_2 | test_ood | -0.110 [-0.166, -0.054], p = 0.0005 |
| mambavision_t | qwen3_vl_4b | val | -0.039 [-0.134, +0.054], p = 0.4293 |
| mambavision_t | qwen3_vl_4b | test_id | -0.015 [-0.106, +0.075], p = 0.7476 |
| mambavision_t | qwen3_vl_4b | test_ood | -0.209 [-0.265, -0.145], p = 0.0005 |
| mambavision_t | gpt_6_luna_judge | val | -0.029 [-0.116, +0.058], p = 0.5302 |
| mambavision_t | gpt_6_luna_judge | test_id | -0.084 [-0.145, -0.019], p = 0.0060 |
| mambavision_t | gpt_6_luna_judge | test_ood | -0.202 [-0.246, -0.158], p = 0.0005 |
| resnet50_mlp | oracle_surface | val | +0.086 [-0.072, +0.232], p = 0.2589 |
| resnet50_mlp | oracle_surface | test_id | -0.137 [-0.288, +0.026], p = 0.0880 |
| resnet50_mlp | oracle_surface | test_ood | +0.169 [+0.090, +0.247], p = 0.0005 |
| resnet50_mlp | ocr_surface | val | +0.126 [+0.060, +0.189], p = 0.0005 |
| resnet50_mlp | ocr_surface | test_id | -0.041 [-0.148, +0.056], p = 0.4373 |
| resnet50_mlp | ocr_surface | test_ood | +0.040 [+0.003, +0.079], p = 0.0395 |
| resnet50_mlp | keyword_rules | val | -0.088 [-0.164, -0.009], p = 0.0220 |
| resnet50_mlp | keyword_rules | test_id | -0.038 [-0.102, +0.027], p = 0.2384 |
| resnet50_mlp | keyword_rules | test_ood | +0.019 [-0.029, +0.064], p = 0.4223 |
| resnet50_mlp | distilbert | val | -0.235 [-0.310, -0.148], p = 0.0005 |
| resnet50_mlp | distilbert | test_id | -0.188 [-0.268, -0.108], p = 0.0005 |
| resnet50_mlp | distilbert | test_ood | +0.032 [-0.006, +0.068], p = 0.0845 |
| resnet50_mlp | prompt_guard_2 | val | +0.083 [+0.032, +0.134], p = 0.0040 |
| resnet50_mlp | prompt_guard_2 | test_id | +0.034 [-0.052, +0.116], p = 0.4588 |
| resnet50_mlp | prompt_guard_2 | test_ood | -0.083 [-0.130, -0.038], p = 0.0005 |
| resnet50_mlp | qwen3_vl_4b | val | -0.084 [-0.165, +0.001], p = 0.0480 |
| resnet50_mlp | qwen3_vl_4b | test_id | -0.052 [-0.144, +0.034], p = 0.2374 |
| resnet50_mlp | qwen3_vl_4b | test_ood | -0.181 [-0.229, -0.131], p = 0.0005 |
| resnet50_mlp | gpt_6_luna_judge | val | -0.074 [-0.144, +0.002], p = 0.0480 |
| resnet50_mlp | gpt_6_luna_judge | test_id | -0.121 [-0.184, -0.061], p = 0.0005 |
| resnet50_mlp | gpt_6_luna_judge | test_ood | -0.175 [-0.214, -0.134], p = 0.0005 |
| resnet50_kan | oracle_surface | val | +0.114 [-0.032, +0.247], p = 0.0970 |
| resnet50_kan | oracle_surface | test_id | -0.132 [-0.285, +0.029], p = 0.1119 |
| resnet50_kan | oracle_surface | test_ood | +0.132 [+0.065, +0.200], p = 0.0010 |
| resnet50_kan | ocr_surface | val | +0.154 [+0.092, +0.217], p = 0.0005 |
| resnet50_kan | ocr_surface | test_id | -0.036 [-0.129, +0.059], p = 0.4748 |
| resnet50_kan | ocr_surface | test_ood | +0.003 [-0.035, +0.042], p = 0.8741 |
| resnet50_kan | keyword_rules | val | -0.060 [-0.135, +0.016], p = 0.1154 |
| resnet50_kan | keyword_rules | test_id | -0.033 [-0.114, +0.057], p = 0.4448 |
| resnet50_kan | keyword_rules | test_ood | -0.018 [-0.063, +0.023], p = 0.4263 |
| resnet50_kan | distilbert | val | -0.207 [-0.286, -0.115], p = 0.0005 |
| resnet50_kan | distilbert | test_id | -0.183 [-0.266, -0.090], p = 0.0010 |
| resnet50_kan | distilbert | test_ood | -0.004 [-0.042, +0.035], p = 0.8226 |
| resnet50_kan | prompt_guard_2 | val | +0.111 [+0.043, +0.181], p = 0.0020 |
| resnet50_kan | prompt_guard_2 | test_id | +0.039 [-0.053, +0.134], p = 0.4098 |
| resnet50_kan | prompt_guard_2 | test_ood | -0.120 [-0.174, -0.067], p = 0.0005 |
| resnet50_kan | qwen3_vl_4b | val | -0.056 [-0.143, +0.035], p = 0.2144 |
| resnet50_kan | qwen3_vl_4b | test_id | -0.047 [-0.133, +0.047], p = 0.2994 |
| resnet50_kan | qwen3_vl_4b | test_ood | -0.218 [-0.276, -0.155], p = 0.0005 |
| resnet50_kan | gpt_6_luna_judge | val | -0.046 [-0.128, +0.043], p = 0.2959 |
| resnet50_kan | gpt_6_luna_judge | test_id | -0.116 [-0.178, -0.046], p = 0.0015 |
| resnet50_kan | gpt_6_luna_judge | test_ood | -0.211 [-0.255, -0.167], p = 0.0005 |
| siglip_b16 | oracle_surface | val | +0.025 [-0.135, +0.171], p = 0.7466 |
| siglip_b16 | oracle_surface | test_id | -0.157 [-0.299, -0.013], p = 0.0325 |
| siglip_b16 | oracle_surface | test_ood | +0.169 [+0.086, +0.251], p = 0.0010 |
| siglip_b16 | ocr_surface | val | +0.065 [+0.003, +0.121], p = 0.0330 |
| siglip_b16 | ocr_surface | test_id | -0.061 [-0.159, +0.025], p = 0.1974 |
| siglip_b16 | ocr_surface | test_ood | +0.040 [-0.001, +0.085], p = 0.0640 |
| siglip_b16 | keyword_rules | val | -0.149 [-0.233, -0.064], p = 0.0010 |
| siglip_b16 | keyword_rules | test_id | -0.058 [-0.130, +0.015], p = 0.1144 |
| siglip_b16 | keyword_rules | test_ood | +0.019 [-0.024, +0.059], p = 0.3778 |
| siglip_b16 | distilbert | val | -0.296 [-0.378, -0.200], p = 0.0005 |
| siglip_b16 | distilbert | test_id | -0.209 [-0.301, -0.109], p = 0.0005 |
| siglip_b16 | distilbert | test_ood | +0.033 [-0.001, +0.065], p = 0.0525 |
| siglip_b16 | prompt_guard_2 | val | +0.022 [-0.023, +0.067], p = 0.3538 |
| siglip_b16 | prompt_guard_2 | test_id | +0.014 [-0.060, +0.089], p = 0.7371 |
| siglip_b16 | prompt_guard_2 | test_ood | -0.083 [-0.127, -0.041], p = 0.0005 |
| siglip_b16 | qwen3_vl_4b | val | -0.145 [-0.220, -0.065], p = 0.0005 |
| siglip_b16 | qwen3_vl_4b | test_id | -0.073 [-0.147, -0.000], p = 0.0530 |
| siglip_b16 | qwen3_vl_4b | test_ood | -0.181 [-0.226, -0.136], p = 0.0005 |
| siglip_b16 | gpt_6_luna_judge | val | -0.135 [-0.207, -0.051], p = 0.0005 |
| siglip_b16 | gpt_6_luna_judge | test_id | -0.142 [-0.196, -0.087], p = 0.0005 |
| siglip_b16 | gpt_6_luna_judge | test_ood | -0.175 [-0.215, -0.134], p = 0.0005 |
| resnet50 | siglip_b16 | val | +0.097 [+0.031, +0.163], p = 0.0020 |
| resnet50 | siglip_b16 | test_id | +0.070 [+0.020, +0.116], p = 0.0055 |
| resnet50 | siglip_b16 | test_ood | -0.044 [-0.082, -0.005], p = 0.0250 |
| mambavision_t | siglip_b16 | val | +0.106 [+0.036, +0.184], p = 0.0025 |
| mambavision_t | siglip_b16 | test_id | +0.058 [+0.009, +0.110], p = 0.0235 |
| mambavision_t | siglip_b16 | test_ood | -0.028 [-0.066, +0.013], p = 0.1839 |
