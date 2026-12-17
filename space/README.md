---
title: PromptShield demo
emoji: 🛡️
colorFrom: red
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
short_description: "Research demo: visual prompt-injection detector (weak)"
models:
- zocnishant/promptshield-resnet50
datasets:
- zocnishant/promptshield-v1
---

# PromptShield demo

**Research demo on synthetic pages, not a production filter.** The v1.0 ResNet-50 detects the attack
styles it was trained on only weakly (test_id AUROC 0.61) and is at chance on unseen ones
(test_ood AUROC 0.47).

Upload a screenshot (letterboxed to 1280×800) or pick one of four test pages. The app shows the score,
the verdict at the frozen validation threshold (0.9349), a patch-logit heatmap, a "shielded view" that
grays out the cells above a patch-logit cutoff (an illustration, not the sanitizer: it can also mask harmless
text, as on the clean example), and the inference latency incl. preprocessing and transfers. It runs on ZeroGPU
(a GPU is attached per request; the model is moved to CUDA once at startup). The model is pinned to the v1.0
release commit of the model repo.

- Paper (PDF): [promptshield_paper_final.pdf](https://github.com/ZocNishant/promptshield/releases/download/v1.0/promptshield_paper_final.pdf)
- Model: [zocnishant/promptshield-resnet50](https://huggingface.co/zocnishant/promptshield-resnet50)
- Dataset: [zocnishant/promptshield-v1](https://huggingface.co/datasets/zocnishant/promptshield-v1)
- Code: [github.com/ZocNishant/promptshield](https://github.com/ZocNishant/promptshield) (this app is `space/app.py`)

While the model repo is private, the Space reads a read token from the Space secret `HF_TOKEN`.
