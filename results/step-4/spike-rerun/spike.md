# Step 4a feasibility spike (U = 9564)

- **N** = 283.25 units
- **Spike:** 0.390 h, 2.500 units actually spent (each session's VM hours x its GPU's rate)
- **Images per run (inference):** 9450

## Sessions

- **Session 1:** NVIDIA RTX PRO 6000 Blackwell Server Edition, R_gpu = 12.35 units/h, 0.149 h = 1.843 units; configs in this report: deit_s16, resnet50, resnet50_kan, resnet50_mlp. Colab page text: You are subscribed to Colab Pro. Available: 283.25 compute units. Usage rate: approximately 12.35 per hour. You have 1 active session.
- **Session 2:** NVIDIA L4, R_gpu = 2.73 units/h, 0.240 h = 0.656 units; configs in this report: mambavision_t. Colab page text: You are subscribed to Colab Pro. Available: 280.19 compute units. Usage rate: approximately 2.73 per hour. You have 1 active session.

## Configurations

Each configuration is costed at the rate of the GPU it ran on.

| config | GPU | R_gpu | status | micro (pairs) | peak alloc / reserved GiB | GPU mean / max s | loader-bound s | e2e mean s | t_upd s (term) | infer img/s | train h | infer h | units/run | head params |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| resnet50 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 12.35 | ok | 8 | 15.0 / 16.2 | 0.192 / 0.192 | 0.042 | 0.196 | 0.196 (e2e_mean) | 224.2 | 0.521 | 0.012 | 6.583 | 4097 |
| deit_s16 | NVIDIA RTX PRO 6000 Blackwell Server Edition | 12.35 | ok | 8 | 11.0 / 11.5 | 0.135 / 0.136 | 0.042 | 0.143 | 0.143 (e2e_mean) | 441.7 | 0.381 | 0.006 | 4.780 | 769 |
| mambavision_t | NVIDIA L4 | 2.73 | ok | 8 | 12.0 / 13.5 | 0.749 / 0.753 | 0.102 | 0.771 | 0.771 (e2e_mean) | 65.1 | 2.049 | 0.040 | 5.704 | 1281 |
| resnet50_kan | NVIDIA RTX PRO 6000 Blackwell Server Edition | 12.35 | ok | 8 | 15.1 / 16.2 | 0.190 / 0.191 | 0.037 | 0.196 | 0.196 (e2e_mean) | 225.3 | 0.521 | 0.012 | 6.582 | 2622080 |
| resnet50_mlp | NVIDIA RTX PRO 6000 Blackwell Server Edition | 12.35 | ok | 8 | 15.0 / 16.2 | 0.191 / 0.191 | 0.041 | 0.195 | 0.195 (e2e_mean) | 226.4 | 0.518 | 0.012 | 6.536 | 262273 |

## Notes

- **mamba-ssm install:** exit 0
- **MambaVision's own window padding (recorded, not ours):** stage 2 50x80 window 14: +6 rows, +4 cols; stage 3 25x40 window 7: +3 rows, +2 cols

## Step 4

- cap = floor(N/2) = 141; 2/3 of cap = 94.000
- planned = spike units + 6 x R_gpu x (train h + infer h) of resnet50, on the GPU it ran on = 41.996
- fits 2/3 of cap: true

## Step 5

- budget = N - floor(N/2) = 142.250
- 12-run projection (3 seeds x resnet50, deit_s16, mambavision_t, resnet50_kan) = 70.943
- 15-run projection (adds 3 x resnet50_mlp) = 90.552
- decided on 15 runs: fits = true

## Decisions

- **reopen_input:** false
- **reopen_no_resume:** false
- **reopen_step5_scope:** false
- **epoch_cut_needed:** false
- suggested epochs if cut: 12 (U = 9564). A suggestion only: the human decides once, before Lock 1, in DECISIONS.
