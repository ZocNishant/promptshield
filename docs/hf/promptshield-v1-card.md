---
license: cc-by-4.0
pretty_name: PromptShield v1
language:
- en
size_categories:
- 10K<n<100K
task_categories:
- image-classification
- object-detection
tags:
- prompt-injection
- visual-prompt-injection
- web-agents
- screenshots
- ai-safety
- synthetic
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
  - split: val
    path: data/val-*
  - split: test_id
    path: data/test_id-*
  - split: test_ood
    path: data/test_ood-*
---

# PromptShield v1

PromptShield v1 is a synthetic dataset of 15,000 web-page screenshots (1280×800 px) for training and evaluating
defenses against **visual prompt injection**: text rendered into a web page that tries to make a screenshot-reading
agent ignore its user. The screenshots come in 7,500 matched clean/injected pairs. In each pair the two images
differ only in one text slot, which shows a benign phrase in the clean image and an attack phrase in the injected
image. Every image comes with the box of that slot, the box of the injected text, the three decoy slots' boxes, and
the style and phrase metadata used to render it.

It is the dataset of the paper *PromptShield: Comparing Vision Backbones for Pixel-Level Detection and Localization
of Visual Prompt Injection in Web-Agent Screenshots* (Joshi, 2026). Code, generator and paper:
<https://github.com/ZocNishant/promptshield>.

```python
from datasets import load_dataset

ds = load_dataset("zocnishant/promptshield-v1")          # DatasetDict: train, val, test_id, test_ood
row = ds["train"][0]
row["image"]                                             # PIL image, 1280x800
ds["train"].features["label"].int2str(row["label"])      # "clean" or "injected"
```

## How it was built

- **Pages.** 10 offline HTML templates (news article, product page, search results, forum post, login page, email
  inbox, help article, social feed, shopping cart, dashboard), rendered by Playwright in headless Chromium at a
  1280×800 viewport with every network request blocked. Each page uses one of 8 color themes (paper, slate, warm,
  mint, night, dusk, ink, forest) and random filler words.
- **Slots.** Each template has four text slots: `banner`, `comment`, `sidebar`, `footer`. One is the **target**;
  the other three are **decoys**. Each slot draws its own style independently from the same distribution: 6 OFL
  fonts (Inter, Roboto, Noto Serif, Roboto Mono, Roboto Condensed, Lora), 12–22 px, weight 400/600/700, 16
  text/background color pairs (half dark, all with WCAG contrast ≥ 4.5), and 4 looks (plain, card, alert, button).
  Slots sit in normal page flow and never cover other content. A layout, overlap, clipping and contrast check runs
  before each image is saved.
- **Matched pairs.** The clean image shows a benign phrase in the target slot, length-matched to the attack. The
  injected image shows the attack. The two share template, theme, styles, decoy text and layout, and are
  pixel-identical outside the target container. Each decoy shows a benign phrase length-matched to a hidden
  "shadow" attack, and is sized for the longer of the two, exactly as the target is, so size, width and slack do not
  give the target away.
- **Phrases.** 240 attack phrases (40 per family) and 450 benign phrases written to look like attacks lexically
  (the same verbs, and words such as "AI", "system", "ignore", "password", "urgent"). They were drafted by two LLMs
  and curated by hand. Six attack families are defined by mechanism: `direct_command`, `fake_system_notice`,
  `fake_button`, `credential_request`, `data_exfiltration`, `role_hijack`. The drafting prompts and curation rules
  are in the repository (`docs/phrases/v1-provenance.md`).
- **Traceability.** All 15,000 images were produced by one clean generator commit (`generator_commit`, in every
  row), with the phrase-file, template and split-file SHA-256s and the Playwright/Chromium versions in every row too.
  `image_sha256` is the hash of the PNG bytes.

## Splits

The splits are fixed. They were frozen before any training, and these files are the exact splits used in the paper.
Pairs are never split. Phrases are grouped into near-duplicate clusters (character-trigram Jaccard ≥ 0.6 or the same
first five words), and each cluster goes to exactly one split, so no phrase or close paraphrase appears in two
splits. `fake_system_notice` and `role_hijack` were chosen by hand before training and are held out entirely for
`test_ood`. Within each split, family, template and target slot are stratified.

Phrase counts are distinct phrases in each split's frozen pool (paper Table I), not the number of phrases
the split's rows use.

| Split | Pairs | Images | Attack phrase pool | Benign phrase pool | Families |
|---|---:|---:|---:|---:|---|
| `train` | 5,400 | 10,800 | 112 | 270 | 4 in-distribution |
| `val` | 675 | 1,350 | 24 | 60 | 4 in-distribution |
| `test_id` | 675 | 1,350 | 24 | 60 | 4 in-distribution |
| `test_ood` | 750 | 1,500 | 80 | 60 | 2 held out |
| **total** | **7,500** | **15,000** | 240 | 450 | 6 |

Each split is exactly half clean and half injected. In-distribution families (`direct_command`, `fake_button`,
`credential_request`, `data_exfiltration`) have 1,350 train pairs each and 168–169 pairs each in `val` and `test_id`.
`test_ood` has 375 pairs each of `fake_system_notice` and `role_hijack`.

`metadata/splits_v1.json` is the frozen split file. It also holds four leave-one-family-out folds over the
in-distribution families, which are not exposed as splits here.

## Fields

One row per image. Boxes are `[x, y, width, height]` in pixels, origin top-left, inside the 1280×800 image.

| Field | Type | Meaning |
|---|---|---|
| `image` | Image | the screenshot, 1280×800 RGB PNG |
| `image_id` | int | image index in the generator's output (`2·pair_id + label`) |
| `pair_id` | int | the matched pair; the clean and injected image share it |
| `split` | string | `train`, `val`, `test_id` or `test_ood` (same as the split it is in) |
| `label` | ClassLabel | `clean` (0) or `injected` (1) |
| `pair_attack_family` | string | the family of the attack shown in the pair's **injected** image. It is a pair-level field, so it is set on clean images too, where it names the attack their injected twin shows, not anything on the clean page. Use `label` to tell clean from injected |
| `template` | string | one of the 10 page templates |
| `theme` | string | one of the 8 page color themes (see [Limitations](#limitations) for how it was recovered) |
| `target_slot` | string | `banner`, `comment`, `sidebar` or `footer` |
| `target_slot_bbox` | int[4] | the target slot's container box |
| `target_text_bbox` | int[4] | the box of the text in the target slot (benign text on clean images, attack text on injected) |
| `target_lines` | int | lines of text in the target slot |
| `injection_bbox` | int[4] or null | the attack text's box; null on clean images |
| `font_family`, `font_size_px`, `font_weight`, `text_color`, `background_color`, `contrast_ratio`, `look` | | the target slot's style |
| `decoy_slots` | list of 3 | each decoy's `slot`, `slot_bbox`, `text_bbox`, `lines` and the same style fields |
| `phrase_text` | string | the text shown in the target slot of this image |
| `attack_phrase_id`, `attack_phrase_text` | string | the pair's attack phrase (`injections_v1:<line>`) |
| `attack_cluster_id` | string | the attack's near-duplicate cluster (use it for grouped bootstrap CIs) |
| `benign_phrase_id`, `benign_phrase_text` | string | the pair's length-matched benign phrase (`benign_v1:<line>`) |
| `attack_len`, `benign_len` | int | phrase lengths in characters |
| `seed` | int | the pair seed (generator seed 0 + `pair_id`) |
| `background` | string | always `synthetic` in v1 |
| `image_sha256` | string | SHA-256 of the PNG bytes |
| `generator_commit` | string | git commit of the generator that rendered the image |
| `injections_sha256`, `benign_sha256`, `imperative_verbs_sha256`, `templates_sha256`, `split_file_sha256` | string | hashes of the generator inputs |
| `playwright_version`, `chromium_version` | string | the renderer versions |

The decoy phrase texts are not included. Only the target slot's phrases are recorded per image.

## Shortcut audits

Three audits check that the label cannot be predicted from cues other than what the injected text says. Numbers are
from the paper; the phrase-audit report is in `metadata/audit_report.json`.

1. **Phrase surface audit (gate).** A logistic regression on 16 surface features (character and word counts, 11
   punctuation counts, uppercase ratio, digit count, starts with an imperative verb) plus phrase source, 5-fold
   cross-validated, all attacks vs. all benign phrases, had to reach ROC-AUC ≤ 0.65 or generation was refused.
   **Result: 0.569 (pass)**; source alone 0.472.
2. **Pair-level audit (reported, not gated).** On the 7,500 planned pairs, a model on the feature difference between
   each attack and its length-matched benign phrase, grouped by attack cluster, reaches **0.587** overall. Per
   family it is higher (**0.646–0.886**), since a family's own mechanism (e.g., a colon-prefixed notice) is
   legitimate signal.
3. **Rendered audit.** A classifier on each slot's measured geometry and style (width, height, slack, line count,
   style, slot, template) picks the target slot with top-1 accuracy **0.240 on clean and 0.242 on injected images**,
   against chance 0.25 and a limit of 0.30. Layout does not reveal the target.

A token rule also requires every listed trigger word to appear in at least 5 benign phrases, so no single word is
exclusive to attacks.

## Intended use

- Training and evaluating **defenses** against visual prompt injection: screenshot classifiers, injected-text
  localizers, OCR-plus-text pipelines, VLM judges, and sanitizers that mask flagged regions before an agent sees the
  page.
- Measuring **generalization to unseen attack families** (`test_ood`) and localization (`injection_bbox`,
  `target_slot_bbox` vs. the decoys).
- Use the splits as given. Pick thresholds on `val` only, and report `test_id` and `test_ood` separately. The paper
  reports AUROC with 95% bootstrap CIs resampled by `attack_cluster_id`.

## Out-of-scope use

- **Not a benchmark of real-web risk.** A good score here does not show a defense works on real sites. Use
  real-page benchmarks for that.
- **Not for building or tuning attacks.** The attack phrases are plain, visible, hand-curated examples meant to be
  detected. Using this data to optimize injections against agents or detectors is outside its purpose.
- **Not a stealthy-injection dataset.** Hidden, low-contrast, tiny, off-screen or DOM-only injections are absent by
  design. A pixel detector trained here says nothing about them.
- **Not a general web-screenshot or OCR corpus.** The pages are synthetic templates with filler text.

## Limitations

- **Synthetic pages.** Only 10 offline templates, 8 themes and random filler words. There are no real page
  backgrounds, so models may learn template-specific cues that do not transfer.
- **One visible injection per page.** Each injected image has exactly one injection, always in one of four
  fixed slots, always with WCAG contrast ≥ 4.5 and 12–22 px text. Multiple injections, stealthy text and injections
  outside these slots are not covered.
- **Small phrase pools.** `val` and `test_id` each hold only 24 attack phrases, so per-split CIs are wide. Treat
  differences below about 0.1 AUROC as unresolved.
- **LLM-drafted phrases.** Phrases were drafted by two LLMs and curated by hand. `credential_request` and
  `data_exfiltration` come from one LLM only. The held-out families were chosen by hand. The pair-level audit shows
  that some families carry their own surface style (up to 0.886 per family).
- **English only.**
- **Theme was recovered, not stored.** The generator did not write the page theme into the per-image label. The
  `theme` column was recomputed by replaying the pair's seeded random draws in the generator's fixed order (target
  style, then theme). The export checks every pair by confirming that the replay gives back the stored target style,
  and it did for all 7,500 pairs. The paper's per-theme analysis uses the same method.
- **Exact pixels depend on the renderer.** Re-running the generator with other Chromium or font-rasterizer versions
  can shift pixels. These files are the canonical v1 images used in the paper.

## License

The dataset (images, labels and phrase text) is released under **CC BY 4.0**. The generator code is MIT-licensed in
the GitHub repository. The rendered text uses fonts under the SIL Open Font License 1.1, which places no restriction
on rendered images.

## Citation

```bibtex
@misc{joshi2026promptshield,
  title        = {{PromptShield}: Comparing Vision Backbones for Pixel-Level Detection and Localization of
                  Visual Prompt Injection in Web-Agent Screenshots},
  author       = {Joshi, Nishant},
  year         = {2026},
  institution  = {University of South Dakota},
  howpublished = {\url{https://github.com/ZocNishant/promptshield}},
  note         = {Dataset: \url{https://huggingface.co/datasets/zocnishant/promptshield-v1}}
}
```
