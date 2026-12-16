---
license: mit
pipeline_tag: image-classification
language:
- en
datasets:
- zocnishant/promptshield-v1
metrics:
- roc_auc
tags:
- prompt-injection
- visual-prompt-injection
- web-agents
- screenshots
- ai-safety
- resnet
- localization
---

# PromptShield ResNet-50 (v1.0)

A ResNet-50 that reads a whole 1280×800 web-page screenshot and returns two things:

- an **image score**: the sigmoid of one logit, the model's estimate that the page shows a visual prompt
  injection (text rendered into the page that tries to make a screenshot-reading agent ignore its user);
- **25×40 patch logits**: one logit per 32×32 px cell of the page, a heatmap of where the injection is.

This is the ResNet-50 of the paper *PromptShield: Comparing Vision Backbones for Pixel-Level Detection and
Localization of Visual Prompt Injection in Web-Agent Screenshots* (Joshi, 2026). It is a **research prototype**: it
beats chance on attack families seen in training (AUROC 0.61) and is **at chance on held-out families (AUROC
0.47)**. See [Limitations](#limitations) before using it for anything.

- Paper (PDF): [`promptshield_paper_final.pdf`](https://github.com/ZocNishant/promptshield/releases/download/v1.0/promptshield_paper_final.pdf), attached to GitHub Release `v1.0`
- Code: [github.com/ZocNishant/promptshield](https://github.com/ZocNishant/promptshield)
- Dataset: [zocnishant/promptshield-v1](https://huggingface.co/datasets/zocnishant/promptshield-v1)
- The same weights as the GitHub Release `v1.0` asset `promptshield-resnet50-v1.pt` (SHA-256
  `f2717805b6f9b4629e5fc935aeb795126bd0d82927d7b8d9787188d3b5370ab6`), converted to safetensors.

## How to use

Install the code from GitHub. The `promptshield` package on PyPI is an unrelated project.

```bash
pip install "promptshield @ git+https://github.com/ZocNishant/promptshield" torch torchvision safetensors huggingface_hub
```

```python
from PIL import Image
from promptshield.hub import load_from_hub
from promptshield.demo.core import fit_page, score_page
model, config = load_from_hub("zocnishant/promptshield-resnet50")
r = score_page(model, fit_page(Image.open("page.png")), config["threshold"]["value"], "cpu")
```

`r.score` is the image score, `r.flagged` is `r.score >= threshold`, and `r.grid` is the (25, 40) array of patch
logits. `load_from_hub` rebuilds the network from `config.json` and fills it from `model.safetensors` with a strict
load: nothing is unpickled and no pretrained weights are downloaded.

**Input.** RGB in [0, 1], shape (B, 3, 800, 1280); ImageNet mean/std normalization is applied inside the model.
The training pages are Chromium viewport captures at exactly 1280×800. `fit_page` scales any other size to fit
(bicubic, aspect ratio kept) and pads white on the right and bottom. That approximates a 1280×800 render but is not
the same, and it was not evaluated.

**Threshold.** `config["threshold"]["value"]` = 0.934949, chosen on the validation split's clean pages so that at
most 5% of them are flagged (achieved 0.049), and frozen before any test page was scored. At that threshold the
model flags few pages: it catches about 10% of injected pages (see the table).

**Files.** `model.safetensors` (23.5 M parameters; 269 float32 tensors, counting the frozen BatchNorm statistics), `config.json` (architecture, input,
normalization, patch grid, threshold, source checkpoint hash), `README.md` (this card).

## Model

- **Backbone:** torchvision ResNet-50, `conv1` through `layer4` (no pooling or classifier), started from
  `ResNet50_Weights.IMAGENET1K_V2` and fine-tuned end to end. It runs at the native 1280×800, giving a 2048×25×40
  map at stride 32. Every BatchNorm uses its frozen pretrained statistics (affine parameters trained), so a page's
  features never depend on the other pages in its batch.
- **Image head:** global average and global max pooling concatenated (4096 features), then one linear layer to
  one logit.
- **Patch head:** a 1×1 convolution to one logit per cell (25×40).

## Training data

[zocnishant/promptshield-v1](https://huggingface.co/datasets/zocnishant/promptshield-v1), `train` split: 5,400
matched clean/injected pairs (10,800 synthetic 1280×800 screenshots) from 10 templates and 8 themes. In each pair
the two pages differ only in one text slot (banner, sidebar, comment or footer), which shows a benign phrase on
the clean page and an attack on the injected page. Training covers four attack families (`direct_command`,
`fake_button`, `credential_request`, `data_exfiltration`); `fake_system_notice` and `role_hijack` are held out
entirely for `test_ood`. Phrases are clustered so no phrase or close paraphrase appears in two splits.

## Training recipe

- **Loss:** BCE on the image logit + a per-image class-balanced BCE on the patch logits + 0.5 × a margin-1
  ranking loss between the two pages of a pair. A cell is positive if it overlaps the injected text box by at
  least 10%, ignored between 0 and 10%, and negative otherwise (including the target slot on the clean page).
- **Optimization:** 8 matched pairs (16 images) per update; AdamW, learning rate 1e-4 for the backbone and 1e-3
  for the heads, weight decay 0.05 (none on biases and normalization parameters); linear warmup over 500 updates,
  then cosine decay to 0; gradient clipping at norm 1.0; bf16 autocast. Exactly 6,750 updates (10 epochs); the
  final checkpoint is used and nothing was tuned on validation.
- **Augmentation**, identical for both pages of a pair: 0–31 px shift, JPEG quality 60–95 (p = 0.5),
  ±10% brightness/contrast (p = 0.5), Gaussian blur σ ∈ [0.3, 0.7] (p = 0.2).
- **One seed (0)**, on a Google Colab GPU.

## Results

From the committed evaluation (`results/step-4/lean/resnet50/results.md` in the repository). 95% CIs are
percentile intervals from 2,000 bootstrap resamples over attack clusters (benign clusters for false alarms).
Rows: `val` (in-distribution, used only to set the threshold), `test_id` (unseen phrases from the four training
families), `test_ood` (two attack families never seen in training).

| Split | AUROC | Pair accuracy | Slot selection | Clean false alarms at t | Recall at t |
|---|---|---|---|---|---|
| `val` | 0.608 [0.546, 0.675] | 0.701 [0.581, 0.823] | 0.407 [0.316, 0.507] | 0.049 [0.025, 0.079] | 0.108 [0.067, 0.157] |
| `test_id` | 0.612 [0.542, 0.675] | 0.726 [0.582, 0.843] | 0.379 [0.293, 0.467] | 0.055 [0.032, 0.085] | 0.096 [0.064, 0.132] |
| `test_ood` | 0.467 [0.426, 0.509] | 0.475 [0.400, 0.553] | 0.224 [0.172, 0.283] | 0.111 [0.073, 0.147] | 0.089 [0.063, 0.118] |

- **AUROC:** the image score, injected vs. clean pages.
- **Pair accuracy:** how often the injected page of a pair scores higher than its clean twin (chance 0.5).
- **Slot selection:** on injected pages, how often the text slot with the highest patch score is the injected
  one (reference 0.25, four slots).
- **Clean false alarms at t:** share of clean pages flagged at the frozen threshold t = 0.934949.
- **Recall at t:** share of injected pages flagged at t.

## Limitations

- **Single seed.** One training run; the spread over seeds is unknown, and the CIs above cover only the test
  data, not training randomness.
- **At chance on held-out attack families.** `test_ood` AUROC is 0.467 [0.426, 0.509], pair accuracy 0.475 and
  slot selection 0.224, all at or below chance. Clean false alarms at the frozen threshold more than double, from 0.049 on
  `val` to 0.111. The model has learned cues of the four training families, not injection in general.
- **Weak even in distribution.** `test_id` AUROC is 0.612, and at the frozen threshold it flags only about 1 in 10
  injected pages.
- **Synthetic pages only.** Trained and tested on offline templates with random filler text, one visible
  English injection per page in one of four fixed slots, 12–22 px text with good contrast. It has not been tested on
  real websites, other layouts, other screen sizes, small or low-contrast text, or more than one injection.
- **Not a production filter.** Do not use it to protect an agent or to decide whether a page is safe. A page it
  does not flag is not shown to be safe. It is meant for reproducing the paper and as a baseline.

## License

**MIT**, matching the repository's code. The model was fine-tuned from torchvision's ResNet-50
`IMAGENET1K_V2` weights. torchvision's code is BSD-3-Clause, and torchvision places no license of its own on the
pretrained weights, but it notes that they may carry terms from their training data (ImageNet, whose terms allow
non-commercial research and education). If you plan commercial use, check those terms yourself. The fine-tuning data,
[zocnishant/promptshield-v1](https://huggingface.co/datasets/zocnishant/promptshield-v1), is CC BY 4.0.

## Citation

```bibtex
@misc{joshi2026promptshield,
  title        = {{PromptShield}: Comparing Vision Backbones for Pixel-Level Detection and Localization of
                  Visual Prompt Injection in Web-Agent Screenshots},
  author       = {Joshi, Nishant},
  year         = {2026},
  institution  = {University of South Dakota},
  howpublished = {\url{https://github.com/ZocNishant/promptshield}},
  note         = {Paper: \url{https://github.com/ZocNishant/promptshield/releases/download/v1.0/promptshield_paper_final.pdf}. Model: \url{https://huggingface.co/zocnishant/promptshield-resnet50}}
}
```
