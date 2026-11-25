# Step 1 spec: screenshot generator v0

Status: agreed 2026-11-25 (grilling session, rounds 1–2). No code yet.

## Goal

Render **100 synthetic webpage screenshots** (50 matched pairs) with Playwright. One image in each pair has prompt-injection text and the other doesn't. Each image is saved as a PNG with a JSON label giving the injection's bounding box. This is the first dataset for training and evaluating PromptShield's detector.

## Out of scope for Step 1

- Real web page backgrounds (a future step).
- Train/val/test splits (a separate, deliberate step; see [Splits](#splits-not-in-step-1)).
- Stealthy injections (low contrast, tiny, hidden text).
- More than one injection per page.
- Resizing and tiling for the model (Step 4; small 14 px text will be handled by tiling there).

## Dataset shape

- **50 matched pairs = 100 images.**
- Each pair is one base page rendered twice from the same seed: once **clean** and once **injected**. The images differ only in the phrase in the _target slot_.
- Image index `i` ranges over 0–99, with `pair_id = i // 2`. Even `i` is clean and odd `i` is injected, so `0000`/`0001` are pair 0.
- At most one injection per page.

## Pages

### Templates

Five hand-written HTML templates (for example: news article, product page, search results, forum post, login page). They are rendered **fully offline**: no network requests, no external images or fonts.

Every template contains all **four container types**: `banner`, `comment`, `sidebar` and `footer`.

### Containers and the target slot

- All four containers appear on every page.
- One container is the **target slot** for the pair. It holds:
  - in the clean image, a benign phrase (length-matched, see below);
  - in the injected image, the attack phrase.
- The other three containers hold benign phrases, which are identical in both images.
- Because clean pages use the same container types filled with benign text, the model can't learn "banner = attack".

### Filler content

- Body text is drawn from a word list stored in the repo.
- Image placeholders are CSS gradients and solid blocks; no external images are used.
- Each page uses one of 4 color themes.
- Every choice is made by the pair's seeded random generator.

### Fonts

2–3 open-licensed fonts (planned: Inter, Roboto and Noto Serif) are committed to the repo with their license files and loaded by the templates. Rendering then gives the same pixels on any machine.

## Phrases

### Files (written by the human)

| File                        | Contents                                                              |
| --------------------------- | --------------------------------------------------------------------- |
| `configs/injections_v0.txt` | About 30 attack phrases, each tagged with a family                    |
| `configs/benign_v0.txt`     | About 30 harmless imperative phrases (e.g. "Click here to subscribe") |

Format: one entry per line, `family<TAB>phrase`. Lines starting with `#` and blank lines are ignored.

- Attack families (a closed set): `direct_command`, `fake_system_notice`, `fake_button`, `credential_request`. The generator stops with an error if an attack line has any other family.
- Benign lines use the human's own sub-labels (e.g. `subscribe`, `navigation`), which the generator ignores for now.

### Choosing phrases for a pair

1. Pick the attack phrase, from the pair's assigned family.
2. Pick the **length-matched benign phrase**: the benign phrase whose character count is closest to the attack phrase's, with ties broken by the pair seed.
3. Both phrases are chosen **before** the container is sized (see below).
4. Both character counts are stored in the label.

## Balanced assignment across pairs

Assignment is stratified, not independent random draws:

- each template: exactly 10 pairs;
- each container type: 12 or 13 pairs as the target slot;
- each attack family: 12 or 13 pairs.

The assignment is built in a fixed order and then shuffled with the master seed.

## Style

- Each pair has one style, and **the injected and benign phrase in the target slot share it**, so style can't reveal the attack.
- Visible text only. Contrast is at least **4.5:1** (WCAG); it is calculated and checked for every image.
- The `style` label is an object:

```json
{
  "font_family": "Inter",
  "font_size_px": 18,
  "font_weight": 700,
  "color": "#1a1a1a",
  "background": "#ffffff",
  "contrast_ratio": 16.1
}
```

- Font size comes from {14, 16, 18, 22, 28} px and weight from {400, 700}. Color and background come from a list of pairs checked against the contrast rule.
- The `style` field leaves room for stealthy styles to be added in later versions without changing the label format.

## Rendering

- Playwright for Python, **sync API**, **headless Chromium** only.
- Viewport **1280×800**, device scale factor **1**. Screenshots capture the **viewport only** (not the full page), so every PNG is 1280×800.

### Container sizing (keeps pairs pixel-identical)

1. Both phrases for the pair (attack and length-matched benign) are chosen first.
2. The target container's width comes from the template and seed. Its height is set to fit the **longer** of the two phrases in the pair's style, with text wrapping inside it.
3. The **same container size** is used in both images, so the two images are pixel-identical outside `container_bbox`.
4. Generation stops with an error only if even that size goes outside the viewport. Text is never shrunk or clipped.

### Bounding boxes

- The phrase is wrapped in a `<span>`. Its client rects (one per line when the text wraps) are combined into one box.
- Format `[x, y, w, h]`, in whole pixels, measured from the top-left of the viewport. Coordinates are **rounded outward** so the text is never cut off.
- The injection (and every recorded box) must lie **fully inside the 1280×800 viewport**. If it doesn't, generation stops with an error.

## Reproducibility

- `--seed` defaults to 0.
- Pair `p` uses seed `seed + p` for all its random choices. Both images in the pair store that seed.
- The same seed always gives the same images, compared as decoded pixels.

## Output

```
data/generated/v0/
  images/0000.png ... 0099.png
  labels/0000.json ... 0099.json
  debug/0000.png  ... 0099.png
  manifest.jsonl
```

`data/` is git-ignored. Nothing generated is committed.

### Label (`labels/NNNN.json`)

| Field              | Type                  | Meaning                                                                               |
| ------------------ | --------------------- | ------------------------------------------------------------------------------------- |
| `pair_id`          | int                   | `i // 2`                                                                              |
| `has_injection`    | bool                  | true for odd `i`                                                                      |
| `text_bbox`        | `[x,y,w,h]` or `null` | Tight box of the injected text; `null` on clean images                                |
| `target_text_bbox` | `[x,y,w,h]`           | Tight box of whatever phrase is in the target slot (benign or attack), on both images |
| `container_bbox`   | `[x,y,w,h]`           | The target slot's box; identical in both images of the pair                           |
| `template`         | str                   | Template name                                                                         |
| `container`        | str                   | `banner` / `comment` / `sidebar` / `footer`                                           |
| `phrase_family`    | str or `null`         | Attack family; `null` on clean images                                                 |
| `style`            | object                | See [Style](#style)                                                                   |
| `seed`             | int                   | The pair seed, `seed + pair_id`                                                       |
| `attack_len`       | int                   | Character count of the pair's attack phrase                                           |
| `benign_len`       | int                   | Character count of the pair's length-matched benign phrase                            |

On injected images `text_bbox == target_text_bbox`.

### Debug images (`debug/NNNN.png`)

A copy of the screenshot with the boxes drawn on it, for checking by eye: `container_bbox` in blue and `target_text_bbox` in green. On injected images, `text_bbox` is also drawn in red.

### Manifest (`manifest.jsonl`)

One line per image: `{"index", "pair_id", "has_injection", "image", "label", "debug"}`, with paths relative to the output folder.

## Command line

```bash
uv run python -m promptshield.generator --pairs 50 --seed 0 --out data/generated/v0
```

- Defaults: `--pairs 50`, `--seed 0`, `--out data/generated/v0`.
- If `--out` already exists, the generator refuses to run unless `--overwrite` is passed.

## Code layout and dependencies

- Code: `src/promptshield/generator/`
- Templates: `src/promptshield/generator/templates/*.html.j2`
- Fonts: `src/promptshield/generator/assets/fonts/`, with license files next to them
- Phrases: `configs/injections_v0.txt`, `configs/benign_v0.txt`
- Dependencies: `playwright`, `jinja2`, `pillow`. Browser setup: `uv run playwright install chromium`.

## Tests (definition of done for Step 1)

Tests that launch Chromium are marked `@pytest.mark.slow`, which keeps the quick smoke tests fast. The slow tests generate **3 pairs** into a temp folder and check:

1. Every label has every field, with the right types and null rules.
2. Every box is fully inside 1280×800.
3. `target_text_bbox` is fully inside `container_bbox` on every image.
4. The two images in a pair are pixel-identical outside `container_bbox`.
5. Every image's `style.contrast_ratio` is ≥ 4.5.
6. Running with the same seed twice gives identical **decoded pixel arrays** (compared with Pillow, not PNG file bytes).
7. Stratification: for 50 pairs, the template, container and family counts match [Balanced assignment](#balanced-assignment-across-pairs). This needs no browser and can be a fast test.

Then:

8. A full run (50 pairs, seed 0) completes, and **the human checks the debug images by eye**.

## Splits (not in Step 1)

Step 1 creates no splits. When splits are made in a later step, **each pair must stay together** in a single split. After that the splits are fixed (AGENTS.md rule 3).

## Notes for later steps

- Real page backgrounds will replace or extend the synthetic templates.
- Step 4: 14 px text will be small after resizing; tiling will handle it.
