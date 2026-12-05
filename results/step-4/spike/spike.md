# Step 4a feasibility spike (U = 9564)

- **GPU:** NVIDIA RTX PRO 6000 Blackwell Server Edition (L4: unmeasured)
- **N** = 283.25 units; **R_gpu** = 12.35 units/h for NVIDIA RTX PRO 6000 Blackwell Server Edition
- **Colab page text:** You are subscribed to Colab Pro. Available: 283.25 compute units. Usage rate: approximately 12.35 per hour. You have 1 active session.
- **Spike hours:** 0.149 (VM uptime when the report was merged)
- **Images per run (inference):** 9450

## Configurations

| config | status | micro (pairs) | peak alloc / reserved GiB | GPU mean / max s | loader-bound s | e2e mean s | t_upd s (term) | infer img/s | train h | infer h | head params |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| resnet50 | ok | 8 | 15.0 / 16.2 | 0.192 / 0.192 | 0.042 | 0.196 | 0.196 (e2e_mean) | 224.2 | 0.521 | 0.012 | 4097 |
| deit_s16 | ok | 8 | 11.0 / 11.5 | 0.135 / 0.136 | 0.042 | 0.143 | 0.143 (e2e_mean) | 441.7 | 0.381 | 0.006 | 769 |
| mambavision_t | **failed** at build: `BackboneFailure: ImportError: This modeling file requires the following packages that were not found in your environment: mamba_ssm. Run `pip install mamba_ssm`` | | | | | | | | | | |
| resnet50_kan | ok | 8 | 15.1 / 16.2 | 0.190 / 0.191 | 0.037 | 0.196 | 0.196 (e2e_mean) | 225.3 | 0.521 | 0.012 | 2622080 |
| resnet50_mlp | ok | 8 | 15.0 / 16.2 | 0.191 / 0.191 | 0.041 | 0.195 | 0.195 (e2e_mean) | 226.4 | 0.518 | 0.012 | 262273 |

## Notes

- **mamba-ssm install:** exit 1

## Step 4

- cap = floor(N/2) = 141; 2/3 of cap = 94.000
- planned = R_gpu x (spike h + 6 x (train h + infer h) of resnet50) = 41.339
- fits 2/3 of cap: true

## Step 5

- budget = N - floor(N/2) = 142.250
- 12-run projection (3 seeds x resnet50, deit_s16, mambavision_t, resnet50_kan) = n/a
- 15-run projection (adds 3 x resnet50_mlp) = n/a
- decided on 15 runs: fits = n/a

## Decisions

- **reopen_input:** true
- **reopen_no_resume:** false
- **reopen_step5_scope:** n/a
- **epoch_cut_needed:** false
- failed configs: mambavision_t
- reopen_step5_scope: Step 5 configs failed: ['mambavision_t']
- suggested epochs if cut: 12 (U = 9564). A suggestion only: the human decides once, before Lock 1, in DECISIONS.
