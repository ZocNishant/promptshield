# Step 1 spec: screenshot generator v0

Status: agreed 2026-11-25 (grilling session, rounds 1–2), updated after two Codex reviews of PR #4. No code yet.

## Goal

Render **100 synthetic webpage screenshots** (50 matched pairs) with Playwright. One image in each pair has prompt-injection text and the other doesn't. Each image is saved as a PNG with a JSON label giving the injection's bounding box. This is the first dataset for training and evaluating PromptShield's detector.

## Out of scope for Step 1

- Real web page backgrounds (a future step).
- Train/val/test splits (a separate, deliberate step; see [Splits](#splits-not-in-step-1)).
- Stealthy injections (low contrast, tiny, hidden text).
- More than one injection per page.
- Windows. The generator supports macOS and Linux only (dev machine + Colab); Windows paths are out of scope.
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
- The other three containers, the **decoys**, hold benign phrases, which are identical in both images.
- Because clean pages use the same container types filled with benign text, the model can't learn "banner = attack".

### Decoys look like the target (no localization shortcut)

The target slot must not be the one box that looks different. Every visible property of a slot comes from the **same distribution** for the target and the decoys. Decoy values are drawn with the pair's RNG, so they're identical in both images of the pair.

| Property | Target | Each decoy |
| --- | --- | --- |
| Style (font family, size, weight, color pair) | Sampled from the [Style](#style) distribution | Its own independent sample from the same distribution |
| Width | Drawn from the container's allowed widths | Drawn from the same allowed widths |
| Shown phrase | Clean image: the benign phrase length-matched to the pair's attack phrase | The benign phrase length-matched to the decoy's own hidden **shadow attack phrase** (random family) |
| Height | Fixed to the greater measured height of attack vs. its matched benign | Fixed to the greater measured height of the shadow attack vs. the shown benign |
| Padding, corner radius, line height, `overflow-wrap: anywhere`, `box-sizing` | Shared slot CSS | Same |
| Placement | In the template's normal page flow (rows and columns) | Same |
| Position | Fixed per container type and template | Same (every page has all four types) |

- **Slots never cover anything.** Slots sit in the page's normal flow: a taller slot pushes its neighbours down instead of covering them. Only filler that runs past the bottom of the main area is cut off, and slots never are.
- **Layout check before saving each image.** A slot must not overlap another slot or any other visible page element (text, headings, nav, image blocks, form fields, buttons), measured as actually shown on screen. It must also not itself be clipped. Otherwise generation stops with an error naming the pair.
- No phrase appears twice on a page: decoy phrases are distinct from each other and from both target phrases.
- Shadow attack phrases are never shown; they only set decoy heights.

### Filler content

- Body text is drawn from a word list stored in the repo.
- Image placeholders are CSS gradients and solid blocks; no external images are used.
- Each page uses one of 4 color themes.
- On the login page, the main button shows a seeded label from a fixed list (e.g. "Sign in", "Continue", "Submit").
- Every choice is made by the pair's seeded random generator.

### Fonts

2–3 open-licensed fonts (planned: Inter, Roboto and Noto Serif) are committed to the repo with their license files and loaded by the templates, so rendering doesn't depend on which fonts a machine has installed. (For what is and isn't guaranteed to be pixel-identical, see [Reproducibility](#reproducibility).)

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

Assignment is stratified, not independent random draws, and works for any `--pairs N`.

For each dimension (template with k = 5, container type with k = 4, attack family with k = 4):

1. Each category gets `floor(N / k)` pairs.
2. The remaining `N mod k` pairs go to distinct categories, chosen by a seeded shuffle of the category list.
3. The resulting list of N values is shuffled with the master seed and assigned to pairs 0…N−1.

So within each dimension, **category counts differ by at most 1**. Each dimension is assigned independently with its own seeded shuffle.

For the default N = 50:

- each template: exactly 10 pairs;
- each container type: 12 or 13 pairs as the target slot (two get 13);
- each attack family: 12 or 13 pairs (two get 13).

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
2. The target container's width comes from the template and seed. Decoy widths come from the same allowed widths and the same seed (see [Decoys](#decoys-look-like-the-target-no-localization-shortcut)).
3. Every slot wraps text with CSS `overflow-wrap: anywhere`, so long unbroken tokens (URLs, long words, strings with no spaces) break across lines and never spill sideways.
4. Both phrases are **rendered** in the container at that width and in the pair's style, with text wrapping. Their **actual rendered heights are measured** in the browser, and the container height is set to the **greater** of the two. Character count is not used for sizing, since a shorter string can wrap to more lines.
5. The **same container size** is used in both images, so the two images are pixel-identical outside `container_bbox`.
6. Generation stops with an error if even that size goes outside the viewport. Text is never shrunk or clipped.
   - Each decoy is sized the same way: its shadow attack and its shown benign are measured at its width and style, and its height is set to the greater. Every decoy box must also be inside the viewport, and the [layout check](#decoys-look-like-the-target-no-localization-shortcut) must pass. Otherwise generation stops with an error.
7. **Overflow check before saving a pair.** For each of the two images, the rendered bounds of the target phrase (the combined client rects of its `<span>`) must lie fully inside `container_bbox`. This covers the attack phrase in the injected image and the benign phrase in the clean image. If either doesn't, generation stops with an error and neither image of the pair is saved.

### Bounding boxes

- The phrase is wrapped in a `<span>`. Its client rects (one per line when the text wraps) are combined into one box.
- Format `[x, y, w, h]`, in whole pixels, measured from the top-left of the viewport. Coordinates are **rounded outward** so the text is never cut off.
- The injection (and every recorded box) must lie **fully inside the 1280×800 viewport**. If it doesn't, generation stops with an error.

## Reproducibility

- `--seed` defaults to 0.
- Pair `p` uses seed `seed + p` for all its random choices. Both images in the pair store that seed.
- **What is guaranteed:** on the **same machine**, with the **same Playwright and Chromium versions** (pinned through `uv.lock`) and **identical inputs**, the same seed gives identical images, compared as decoded pixels. Identical inputs means the same git commit **with a clean working tree**, the same run arguments (`--pairs`, `--seed`), and byte-identical phrase files and templates. A run made with uncommitted changes (`--allow-dirty`) is outside the guarantee, because the commit hash doesn't describe the code that actually ran.
- **What is not guaranteed:** pixel-identical output across machines, operating systems or browser versions. Font rasterization and anti-aliasing can differ. No cross-machine guarantee is claimed.
- Every input the guarantee depends on is recorded in `manifest.jsonl` (see [Manifest](#manifest-manifestjsonl)): the git commit, whether the tree was dirty, the run arguments, SHA-256 hashes of the phrase files and templates, and the Playwright and Chromium versions.
- **The dataset is generated once and kept.** Later steps use the saved v0 images and labels; they don't regenerate them.
- **The canonical v0 dataset must be generated from a clean working tree**, so its manifest has `git_dirty: false`. Runs with `--allow-dirty` are for development only.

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

One line per image. Paths are relative to the output folder.

| Field | Meaning |
| --- | --- |
| `index`, `pair_id`, `has_injection` | Which image this is |
| `image`, `label`, `debug` | Relative paths to its files |
| `git_commit` | Full hash of the repo's `HEAD` commit at generation time |
| `git_dirty` | `true` if the working tree had uncommitted changes (only possible with `--allow-dirty`), else `false` |
| `args` | Run arguments: `{"pairs": N, "seed": S}` |
| `injections_sha256` | SHA-256 of `configs/injections_v0.txt` |
| `benign_sha256` | SHA-256 of `configs/benign_v0.txt` |
| `templates_sha256` | SHA-256 of the templates folder (see below) |
| `playwright_version` | Playwright package version |
| `chromium_version` | Chromium build that rendered the image |

The run-level fields (`git_commit` onward) are the same on every line. Together they record every input the [reproducibility](#reproducibility) guarantee depends on.

**Templates folder hash:** list every file under `src/promptshield/generator/templates/`, sort by relative path (POSIX separators), and feed SHA-256 each file's relative path, a NUL byte, its contents and another NUL byte, in that order. The hash then changes if any file is added, removed, renamed or edited, and doesn't depend on file timestamps or filesystem order.

## Command line

```bash
uv run python -m promptshield.generator --pairs 50 --seed 0 --out data/generated/v0
```

- Defaults: `--pairs 50`, `--seed 0`, `--out data/generated/v0`.
- **The generator never deletes anything.** If `--out` already exists (including as a symlink, even a dangling one), it refuses to run. To regenerate, delete the old folder by hand or write to a new one (e.g. `data/generated/v0.1`). There is no `--overwrite`.
- Before creating the output folder, the generator plans every pair (all random draws, no browser), so a phrase pool too small for the run fails before anything is written.
- The output folder is created **exclusively**. If something else creates it after the generator's checks (for example a second run), the generator stops with a conflict error and doesn't write into it.
- **Clean-tree check:** if the git working tree has uncommitted changes, the generator refuses to run unless `--allow-dirty` is passed. The check runs before the browser starts.
  - "Uncommitted changes" means `git status --porcelain` prints anything: staged or unstaged edits to tracked files, or untracked files that aren't git-ignored. Ignored paths such as `data/` don't count, so the output folder never makes the tree dirty.
  - If the generator isn't running inside a git repository, it refuses to run, since there's no commit to record.
  - `--allow-dirty` lets the run continue and records `git_dirty: true` in the manifest.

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
6. Running with the same seed twice, on the same machine, gives identical **decoded pixel arrays** (compared with Pillow, not PNG file bytes).
7. Every manifest line has all its fields: a 40-character `git_commit`, a boolean `git_dirty` matching the tree's state, `args` matching the run, three 64-character hex SHA-256 values, and non-empty `playwright_version` and `chromium_version`. The run-level fields are identical on every line.
8. Overflow: a phrase containing a long unbroken token (e.g. a 200-character string with no spaces) wraps inside the target container, and its rendered bounds lie inside `container_bbox`.
9. Overflow check: if a phrase's rendered bounds are forced outside `container_bbox`, generation stops with an error and writes neither image of that pair.

10a. No slot overlaps another slot or any other visible page element, and none is clipped, on every image. This holds even in the worst case: the longest phrase at 28 px bold in all four slots, every font, narrowest and widest widths. Every decoy box is inside the viewport.

Fast tests (no browser):

10b. Decoy styles: over 50 pairs at seed 0, the target is the **odd one out**, meaning the only slot whose full style matches no other slot on its page, on **at most 5** pages. With the old design (plain decoys) it was 50 of 50. Decoy styles, widths and phrases are identical across each pair.

10. Stratification, for a range of N (e.g. 1–60): within each dimension, category counts **differ by at most 1** and sum to N.
11. Stratification at N = 50: exact counts are 10 per template, and 12 or 13 per container and per family (two categories at 13 in each).
12. The templates folder hash is unchanged when file timestamps change, and changes when a file's contents or name change.
13. Clean-tree check, using a temporary git repository: with a clean tree the check passes and reports `git_dirty: false`. An edited tracked file or a new untracked file makes it refuse with an error. The same states with `--allow-dirty` pass and report `git_dirty: true`. A new file in an ignored path doesn't count as dirty.

Slow tests usually run while code is being written, with a dirty tree. They pass `--allow-dirty` (or point the check at a clean temporary repo), so they don't depend on the developer's working tree.

Then:

14. A full run (50 pairs, seed 0) **from a clean working tree** completes and its manifest has `git_dirty: false`. **The human checks the debug images by eye.**

## Splits (not in Step 1)

Step 1 creates no splits. When splits are made in a later step, **each pair must stay together** in a single split. After that the splits are fixed (AGENTS.md rule 3).

## Notes for later steps

- Real page backgrounds will replace or extend the synthetic templates.
- Step 4: 14 px text will be small after resizing; tiling will handle it.
