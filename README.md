# PromptShield

**Can a vision model spot prompt-injection text in a web-page screenshot, from pixels alone, before an AI agent reads it?**

[![Live demo](https://img.shields.io/badge/%F0%9F%A4%97%20Space-live%20demo-yellow)](https://huggingface.co/spaces/zocnishant/promptshield-demo)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-promptshield--resnet50-blue)](https://huggingface.co/zocnishant/promptshield-resnet50)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-promptshield--v1-blue)](https://huggingface.co/datasets/zocnishant/promptshield-v1)
[![Paper](https://img.shields.io/badge/Paper-PDF%20(v1.0)-red)](https://github.com/ZocNishant/promptshield/releases/download/v1.0/promptshield_paper_final.pdf)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZocNishant/promptshield/blob/main/notebooks/reproduce_paper_results.ipynb)

<p align="center">
  <img src="docs/img/space-demo.png" width="860"
       alt="The PromptShield demo Space scoring a synthetic test page: verdict, patch-logit heatmap and shielded view">
  <br><em>The demo Space on example 01 from <a href="app/examples"><code>app/examples</code></a> (a <code>test_id</code> page):
  flagged at the frozen threshold, the patch-logit heatmap, and the shielded view (an illustration, not a sanitizer).</em>
</p>

> **Research prototype.** All results are on synthetic pages, and the vision-model results are single-seed (DistilBERT
> is a 3-seed mean). Not a production filter: do not use it to protect a real agent.

## What it is

PromptShield is a controlled benchmark for *visual prompt injection*: 7,500 matched clean/injected 1280×800 web-page
screenshot pairs that differ only in one text slot, with phrase-disjoint splits and two of six attack families held out
for an out-of-distribution test. On it we train pixel-only detectors (ResNet-50, DeiT-S, MambaVision-T, SigLIP ViT-B/16,
and MLP and KAN head variants), each with an image head that scores the page and a patch head that outputs patch
scores for localization, and compare them with seven text and VLM baselines. The answer is a negative result: none of
the six vision configurations we trained generalizes to the two held-out attack families.

## Key findings

- **Seen attack families: weak.** ResNet-50 has the highest observed `test_id` AUROC, 0.61, but no backbone separates
  from another on either test split (every pairwise CI includes 0).
  The six vision models pick the injected slot on 0.29–0.50 of injected pages (chance 0.25).
- **Held-out attack families: at chance.** All six vision models land at `test_ood` AUROC 0.47–0.51.
- **VLM judges transfer best, but not enough.** Zero-shot Qwen3-VL-4B and a GPT judge both reach `test_ood` AUROC 0.69;
  no method we test is usable on the held-out families.
- **Late fusion helps in distribution only.** Fusing ResNet-50, DistilBERT, Qwen3-VL-4B and GPT judge scores reaches
  `test_id` AUROC 0.79 (DistilBERT alone: 0.77, with overlapping CIs); out of distribution, every fusion is below
  Qwen3-VL-4B alone.

Full results with 95% CIs: [main results table](docs/GUIDE.md#main-results) and the
[paper](https://github.com/ZocNishant/promptshield/releases/download/v1.0/promptshield_paper_final.pdf).

## What's open / v2 plan

From [PLAN.md](PLAN.md) (v2 target: 2027-01-10):

- **Ship:** dataset, model and demo Space on Hugging Face, this README, then make everything public.
- **Distillation:** distill Qwen3-VL-4B judge scores into a small, fast vision detector.
- **External eval:** test the localizer on an external benchmark with evidence boxes and/or WAInjectBench.
- **Agent demo:** an open-weights browser agent on a few pages, with and without PromptShield.
- **Write-up:** v2 paper on arXiv and a blog post.
- **Still open from v1:** 3 seeds, leave-one-family-out folds, Grad-CAM vs. true boxes, PGD and adaptive attacks, a real
  sanitizer that masks flagged regions, and real Mind2Web page backgrounds.

## Quickstart

Score a screenshot with the released model (install from GitHub; the `promptshield` package on PyPI is unrelated):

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

`r.score` is the image score, `r.flagged` the verdict at the frozen threshold, and `r.grid` the 25×40 patch logits.

**Reproduce the paper's numbers** (CPU, no dataset needed): the
[results notebook](notebooks/reproduce_paper_results.ipynb)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZocNishant/promptshield/blob/main/notebooks/reproduce_paper_results.ipynb)
recomputes the main table and checks every number against the paper.

**More:** the [detailed guide](docs/GUIDE.md) covers the
[full reproduction](docs/GUIDE.md#reproduce-the-papers-numbers-cpu-5-min), the [local demo](docs/GUIDE.md#try-the-demo),
[training](docs/GUIDE.md#train-a-model-colab-gpu), [dataset regeneration](docs/GUIDE.md#regenerate-the-dataset), the
[project structure](docs/GUIDE.md#project-structure) and [credits](docs/GUIDE.md#credits). How it was built:
[PLAN.md](PLAN.md), [DECISIONS.md](DECISIONS.md), [PROGRESS.md](PROGRESS.md); agents read [AGENTS.md](AGENTS.md).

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

## License

- **Code:** [MIT](LICENSE). Vendored and third-party components keep their own licenses, and MambaVision (used in the
  MambaVision-T experiments) is non-commercial; see [License](docs/GUIDE.md#license) in the guide.
- **Data:** [CC BY 4.0](https://huggingface.co/datasets/zocnishant/promptshield-v1) (`zocnishant/promptshield-v1`).
- **Model:** [MIT](https://huggingface.co/zocnishant/promptshield-resnet50). It is fine-tuned from torchvision's
  ImageNet weights, which may carry ImageNet's terms (non-commercial research and education); check them before
  commercial use.
