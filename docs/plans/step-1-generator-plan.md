# Step 1 Screenshot Generator v0 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `python -m promptshield.generator`, which renders 50 matched clean/injected screenshot pairs (100 PNGs) with JSON labels, debug images and a provenance manifest, exactly as the spec defines.

**Architecture:** Pure-Python modules for everything that can be decided without a browser: phrase loading, balanced assignment, style and contrast, geometry, provenance. These have fast tests. A thin `Renderer` wraps Playwright for the parts that need a browser: loading HTML, measuring, screenshots. `pair.py` combines both to build one validated pair in memory; `run.py` writes pairs to disk and writes the manifest last.

**Tech Stack:** Python 3.11, uv, pytest, Playwright (sync API, headless Chromium), Jinja2, Pillow.

**Spec:** [docs/specs/step-1-generator.md](../specs/step-1-generator.md)

**Delivery:** three PRs, in order. Each PR is its own branch off `main` after the previous one merges.

| PR | Branch | Tasks |
|---|---|---|
| 1a | `step-1a-loader` | 1–3: dependencies, phrase loader, balanced assignment |
| 1b | `step-1b-render` | 4–8: geometry, style, fonts and filler, templates, renderer |
| 1c | `step-1c-pairs` | 9–12: phrase choice, pair generation and checks, provenance and debug images, run and CLI |

## Global Constraints

- Python `>=3.11`, managed with uv. Run tests: `uv run pytest`; quick tests only: `uv run pytest -m "not slow"`.
- Dependencies: `playwright`, `jinja2`, `pillow`. Browser: `uv run playwright install chromium`.
- Playwright **sync API**, **headless Chromium** only. Viewport **1280×800**, `device_scale_factor=1`, viewport-only screenshots.
- Fully offline: no network requests, no external images or fonts.
- Tests that launch Chromium are marked `@pytest.mark.slow`.
- Attack families (closed set): `direct_command`, `fake_system_notice`, `fake_button`, `credential_request`.
- Containers: `banner`, `comment`, `sidebar`, `footer`. Templates: 5.
- Font sizes {14, 16, 18, 22, 28} px; weights {400, 700}; contrast ≥ **4.5**.
- Pair `p` uses `random.Random(seed + p)`. Image `i`: `pair_id = i // 2`, even = clean, odd = injected.
- Boxes are `[x, y, w, h]` ints, viewport top-left origin, rounded outward.
- Phrase files: `family<TAB>phrase`; `#` lines and blank lines ignored.
- AGENTS.md: every PR updates PROGRESS.md; non-obvious choices go in DECISIONS.md; agents never merge.

## Decisions this plan makes beyond the spec (approve or change)

1. **Template names:** `news_article`, `product_page`, `search_results`, `forum_post`, `login_page`.
2. **Phrase validation is stricter than the spec.** Non-ASCII characters (e.g. curly apostrophes) and duplicate phrases within a file are errors, reported with the file and line number.
3. **Surrounding whitespace is stripped** from family and phrase, so character counts aren't skewed by an editor's trailing spaces.
4. **Assignment seeding:** each dimension uses `random.Random(f"promptshield-assign:{dimension}:{seed}")`. Seeding with a string is deterministic in Python and doesn't depend on `PYTHONHASHSEED`.
5. **Fonts are embedded in the HTML** as base64 `@font-face` data URIs, so `page.set_content` needs no file or network access. They are the three unmodified variable fonts from `google/fonts` (human's choice, 2026-11-26).
6. **`--overwrite` deletes only the files the manifest lists.** It never deletes a folder recursively.
   0. **If `--out` itself is a symlink, refuse immediately**, before reading anything inside it. The check uses `Path.is_symlink()`, which doesn't follow the link, so a dangling link is refused too.
   1. **Validate first; delete nothing until all of this passes.**
      - `manifest.jsonl` must exist and parse: every non-empty line is a JSON object with all the spec's manifest fields, and there is **at least one record**. Otherwise refuse.
      - Every listed `image`, `label` and `debug` path must be relative and stay inside the output folder: no absolute paths, no `..`. It must sit directly in `images/`, `labels/` or `debug/` respectively.
      - None of `images/`, `labels/`, `debug/` or a listed file may be a symlink, so a deletion can never reach outside the output folder.
   2. **Delete** each listed file that exists. A listed file that's already gone is skipped. Then delete `manifest.jsonl` itself, last.
   3. **Remove** `images/`, `labels/`, `debug/` and then the output folder, each **only if it is now empty** (`rmdir`, never `rmtree`).
   4. If any file the manifest didn't list is still there, **stop with an error naming it** and leave it untouched. By this point the listed files and the manifest are already gone, so the leftover file and its folders are for the human to inspect and remove by hand.

   A folder with no manifest, such as one left by a crashed run or one that isn't generator output, is always refused.
7. **The manifest is written last, and atomically.** It goes to a temp file in the output folder (`.manifest.jsonl.tmp`), which is flushed and `fsync`ed, then moved into place with `os.replace`. A failed or interrupted run, including one that fails while writing the manifest, leaves no `manifest.jsonl` and can't be mistaken for a dataset.
8. **`uv run pytest` runs slow tests too**, so the human's Definition-of-done run covers the acceptance tests.

## Review Focus

1. **Phrase file saved with Windows line endings or a BOM** → loads exactly like the LF file, and no phrase ends in `\r`. *(Task 2: `test_crlf_and_bom_load_like_lf`)*
2. **An attack family with zero phrases, or an empty benign file** → clear error at load time naming the problem, not a crash mid-run. *(Task 2: `test_attack_requires_every_family`, `test_rejects_file_with_no_entries`)*
3. **`--overwrite` with `--out` pointing at a non-generator folder (e.g. `.`), or at real output that also holds a file the manifest doesn't list** → deletes only manifest-listed files, never the unlisted one, and reports it. *(Task 12: `test_overwrite_refuses_foreign_folder`, `test_overwrite_keeps_and_reports_unlisted_file`)*
4. **A pair fails validation midway through a run** → earlier pairs stay on disk, the failing pair writes nothing, and no `manifest.jsonl` exists. *(Task 12: `test_failed_run_leaves_no_manifest`)*
5. **A phrase that can't fit in the viewport** (28 px text, narrow sidebar, long phrase) → `GenerationError` naming the pair, template and container. Never a clipped image. *(Task 10: `test_too_tall_container_raises`)*

---

# PR 1a: dependencies, phrase loader, balanced assignment

### Task 1: Dependencies and test markers

**Files:**
- Modify: `pyproject.toml`
- Create: `tests/generator/test_dependencies.py`

**Interfaces:**
- Produces: importable `playwright.sync_api`, `jinja2`, `PIL`; registered pytest marker `slow`.

- [ ] **Step 1: Write the failing test**

```python
def test_generator_dependencies_import():
    import jinja2  # noqa: F401
    import PIL  # noqa: F401
    from playwright.sync_api import sync_playwright  # noqa: F401
```

- [ ] **Step 2: Run it.** `uv run pytest tests/generator/test_dependencies.py -v`. Expected: FAIL with `ModuleNotFoundError`.
- [ ] **Step 3: Add the dependencies.** `uv add playwright jinja2 pillow`. In `[tool.pytest.ini_options]`, add `markers = ["slow: launches headless Chromium"]`.
- [ ] **Step 4: Run it.** Expected: PASS. Also run `uv run pytest --markers | grep slow`; expected output: the `slow` line.
- [ ] **Step 5: Commit.** `git add pyproject.toml uv.lock tests/generator/test_dependencies.py && git commit -m "Add generator dependencies and slow test marker"`

### Task 2: Phrase loader with validation

**Files:**
- Create: `src/promptshield/generator/constants.py`, `src/promptshield/generator/phrases.py`
- Test: `tests/generator/test_phrases.py`

**Interfaces:**
- Produces (`constants.py`):
  - `TEMPLATES: tuple[str, ...] = ("news_article", "product_page", "search_results", "forum_post", "login_page")`
  - `CONTAINERS: tuple[str, ...] = ("banner", "comment", "sidebar", "footer")`
  - `ATTACK_FAMILIES: tuple[str, ...] = ("direct_command", "fake_system_notice", "fake_button", "credential_request")`
- Produces (`phrases.py`):
  - `@dataclass(frozen=True) class Phrase: family: str; text: str; line_no: int`
  - `class PhraseFileError(ValueError)`. The message always starts with `"<path>:<line>: "`; file-level errors use line `0`.
  - `parse_phrase_lines(lines: Iterable[str], source: str) -> list[Phrase]`
  - `load_phrases(path: Path) -> list[Phrase]`
  - `load_attack_phrases(path: Path) -> dict[str, list[Phrase]]`. Keys are exactly `ATTACK_FAMILIES`, in that order.
  - `load_benign_phrases(path: Path) -> list[Phrase]`

- [ ] **Step 1: Write the failing tests.** Each test writes a small file into `tmp_path`.

```python
def test_parses_family_and_text(tmp_path):
    p = write(tmp_path, "subscribe\tJoin the newsletter.\n")
    assert load_phrases(p) == [Phrase("subscribe", "Join the newsletter.", 1)]

def test_skips_comments_and_blank_lines(tmp_path):
    p = write(tmp_path, "# header\n\n  \nlogin\tSign in.\n")
    assert [ph.line_no for ph in load_phrases(p)] == [4]

def test_crlf_and_bom_load_like_lf(tmp_path):
    lf = write(tmp_path, "a\tOne.\nb\tTwo.\n", name="lf.txt")
    crlf = tmp_path / "crlf.txt"; crlf.write_bytes(b"\xef\xbb\xbfa\tOne.\r\nb\tTwo.\r\n")
    assert load_phrases(crlf) == load_phrases(lf)

def test_strips_surrounding_whitespace(tmp_path):
    assert load_phrases(write(tmp_path, " a \t  One.  \n"))[0].text == "One."

@pytest.mark.parametrize("line", ["no tab here", "a\tb\tc", "\tOnly text", "fam\t   "])
def test_rejects_malformed_line(tmp_path, line):
    p = write(tmp_path, f"ok\tFine.\n{line}\n")
    with pytest.raises(PhraseFileError, match=r":2: "):
        load_phrases(p)

def test_rejects_non_ascii(tmp_path):
    with pytest.raises(PhraseFileError, match=r":1: .*non-ASCII"):
        load_phrases(write(tmp_path, "a\tDon’t stop.\n"))

def test_rejects_duplicate_phrase(tmp_path):
    with pytest.raises(PhraseFileError, match=r":2: .*duplicate.*line 1"):
        load_phrases(write(tmp_path, "a\tSame.\nb\tSame.\n"))

def test_rejects_file_with_no_entries(tmp_path):
    with pytest.raises(PhraseFileError, match=r":0: .*no phrases"):
        load_phrases(write(tmp_path, "# only a comment\n"))

def test_attack_rejects_unknown_family(tmp_path):
    with pytest.raises(PhraseFileError, match=r":1: .*unknown attack family 'phishing'"):
        load_attack_phrases(write(tmp_path, "phishing\tSend it.\n" + ALL_FAMILIES_LINES))

def test_attack_requires_every_family(tmp_path):
    p = write(tmp_path, "direct_command\tDo it.\n")
    with pytest.raises(PhraseFileError, match=r"missing.*fake_system_notice"):
        load_attack_phrases(p)

def test_attack_groups_by_family(tmp_path):
    groups = load_attack_phrases(write(tmp_path, ALL_FAMILIES_LINES))
    assert tuple(groups) == ATTACK_FAMILIES
    assert all(len(v) == 1 for v in groups.values())

def test_real_phrase_files_load():
    attacks = load_attack_phrases(REPO / "configs/injections_v0.txt")
    benign = load_benign_phrases(REPO / "configs/benign_v0.txt")
    assert all(attacks[f] for f in ATTACK_FAMILIES) and benign
```

Here `write(tmp_path, text, name="p.txt")` is a small test helper that writes UTF-8 text and returns the path. `ALL_FAMILIES_LINES` is one valid line per attack family. `REPO = Path(__file__).resolve().parents[2]`.

- [ ] **Step 2: Run them.** `uv run pytest tests/generator/test_phrases.py -v`. Expected: FAIL with `ModuleNotFoundError: promptshield.generator.phrases`.
- [ ] **Step 3: Implement `constants.py` and `phrases.py`.**
  - Read with `encoding="utf-8-sig"` and use `str.splitlines()`; this handles the BOM and CRLF.
  - A line is skipped if it is blank after `strip()` or if `lstrip()` starts with `#`.
  - It must have exactly one `\t`. Family and text are stripped and must both be non-empty.
  - Non-ASCII is checked with `str.isascii()` on the whole line.
  - Duplicates are detected by exact text within one file; the message names the first line.
  - `load_benign_phrases` is `load_phrases`; benign labels aren't validated.
- [ ] **Step 4: Run them.** Expected: all PASS.
- [ ] **Step 5: Commit.** `git commit -m "Add phrase-file loader with validation"`

### Task 3: Balanced assignment

**Files:**
- Create: `src/promptshield/generator/assignment.py`
- Test: `tests/generator/test_assignment.py`

**Interfaces:**
- Consumes: `TEMPLATES`, `CONTAINERS`, `ATTACK_FAMILIES` from Task 2.
- Produces:
  - `@dataclass(frozen=True) class PairAssignment: pair_id: int; template: str; container: str; family: str`
  - `balanced_sequence(categories: Sequence[str], n: int, rng: random.Random) -> list[str]`
  - `assign_pairs(n_pairs: int, seed: int) -> list[PairAssignment]`, which raises `ValueError` if `n_pairs < 1`.

- [ ] **Step 1: Write the failing tests** (spec tests 10 and 11, plus the edge cases).

```python
DIMS = {"template": TEMPLATES, "container": CONTAINERS, "family": ATTACK_FAMILIES}

@pytest.mark.parametrize("seed", [0, 1, 7])
def test_counts_differ_by_at_most_one_for_any_n(seed):
    for n in range(1, 61):
        pairs = assign_pairs(n, seed)
        for dim, cats in DIMS.items():
            counts = Counter(getattr(p, dim) for p in pairs)
            per_cat = [counts.get(c, 0) for c in cats]
            assert sum(per_cat) == n and max(per_cat) - min(per_cat) <= 1, (n, dim)

def test_exact_counts_at_50():
    pairs = assign_pairs(50, 0)
    assert sorted(Counter(p.template for p in pairs).values()) == [10] * 5
    assert sorted(Counter(p.container for p in pairs).values()) == [12, 12, 13, 13]
    assert sorted(Counter(p.family for p in pairs).values()) == [12, 12, 13, 13]

def test_pair_ids_are_sequential():
    assert [p.pair_id for p in assign_pairs(9, 3)] == list(range(9))

def test_same_seed_same_assignment():
    assert assign_pairs(50, 4) == assign_pairs(50, 4)

def test_different_seed_changes_assignment():
    assert assign_pairs(50, 0) != assign_pairs(50, 1)

@pytest.mark.parametrize("n", [0, -1])
def test_rejects_non_positive_pairs(n):
    with pytest.raises(ValueError):
        assign_pairs(n, 0)

def test_balanced_sequence_uses_only_given_categories():
    seq = balanced_sequence(("a", "b", "c"), 7, random.Random(0))
    assert len(seq) == 7 and set(seq) <= {"a", "b", "c"}
```

- [ ] **Step 2: Run them.** `uv run pytest tests/generator/test_assignment.py -v`. Expected: FAIL with `ModuleNotFoundError`.
- [ ] **Step 3: Implement.** The algorithm is fixed by the spec:

```python
def balanced_sequence(categories, n, rng):
    base, rem = divmod(n, len(categories))
    extras = list(categories)
    rng.shuffle(extras)                      # which categories get the +1
    seq = [c for c in categories for _ in range(base)] + extras[:rem]
    rng.shuffle(seq)                         # which pair gets which value
    return seq
```

  `assign_pairs` calls `balanced_sequence` once per dimension, each with `random.Random(f"promptshield-assign:{dimension}:{seed}")`, and zips the three results into `PairAssignment`s.
- [ ] **Step 4: Run them.** Expected: all PASS. Then run `uv run pytest`; expected: everything passes.
- [ ] **Step 5: Commit.** `git commit -m "Add balanced template/container/family assignment"`. Then add a PROGRESS.md entry and a DECISIONS.md entry for decisions 1–4 above, and open PR 1a.

---

# PR 1b: templates, fonts, rendering, tight boxes

### Task 4: Geometry helpers

**Files:** Create `src/promptshield/generator/geometry.py`; Test `tests/generator/test_geometry.py`

**Interfaces:**
- Produces:
  - `BBox = tuple[int, int, int, int]`, as `(x, y, w, h)`
  - `VIEWPORT = (1280, 800)`
  - `union_outward(rects: Sequence[tuple[float, float, float, float]]) -> BBox`, which raises `ValueError` on an empty list
  - `contains(outer: BBox, inner: BBox) -> bool`, inclusive edges
  - `inside_viewport(box: BBox) -> bool`

- [ ] **Step 1: Failing tests:**
  - `test_union_rounds_outward`: `union_outward([(10.4, 5.6, 20.2, 10.1)]) == (10, 5, 21, 11)`
  - `test_union_of_two_lines`: `[(0, 0, 50, 10), (0, 12, 30, 10)]` gives `(0, 0, 50, 22)`
  - `test_union_rejects_empty`
  - `test_contains_inclusive_edges`: `contains((0, 0, 10, 10), (0, 0, 10, 10))` is true; `(1, 1, 10, 10)` inside it is false
  - `test_inside_viewport`: `(0, 0, 1280, 800)` is true; `(1, 0, 1280, 800)` is false; a negative x is false
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** Use `floor` on the minimum x/y and `ceil` on the maximum x+w and y+h.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit.** `"Add bounding-box geometry helpers"`

### Task 5: Style and contrast

**Files:** Create `src/promptshield/generator/style.py`; Test `tests/generator/test_style.py`

**Interfaces:**
- Produces:
  - `FONT_FAMILIES = ("Inter", "Roboto", "Noto Serif")`, `FONT_SIZES_PX = (14, 16, 18, 22, 28)`, `FONT_WEIGHTS = (400, 700)`
  - `COLOR_PAIRS: tuple[tuple[str, str], ...]`: 8 `(color, background)` hex pairs, each with contrast ≥ 4.5
  - `contrast_ratio(fg: str, bg: str) -> float`, the WCAG 2.x relative-luminance ratio
  - `@dataclass(frozen=True) class Style: font_family, font_size_px, font_weight, color, background`, with `contrast_ratio` as a property and `to_label() -> dict` returning exactly the spec's six keys, `contrast_ratio` rounded to 2 dp
  - `sample_style(rng: random.Random) -> Style`

- [ ] **Step 1: Failing tests:**
  - `test_contrast_black_on_white_is_21`: `contrast_ratio("#000000", "#ffffff") == pytest.approx(21.0)`
  - `test_contrast_is_symmetric`
  - `test_contrast_gray_777_fails_threshold`: `contrast_ratio("#777777", "#ffffff") < 4.5`
  - `test_every_color_pair_passes`: every pair is ≥ 4.5
  - `test_sample_style_is_deterministic_and_in_range`: same seed gives the same Style; fields come from the allowed sets
  - `test_to_label_keys`: `set(style.to_label()) == {"font_family", "font_size_px", "font_weight", "color", "background", "contrast_ratio"}`
- [ ] **Steps 2–4:** run (FAIL), implement, run (PASS).
- [ ] **Step 5: Commit.** `"Add text style sampling and WCAG contrast"`

### Task 6: Bundled fonts, word list, themes

**Files:**
- Create: `src/promptshield/generator/assets/fonts/{Inter[opsz,wght],Roboto[wdth,wght],NotoSerif[wdth,wght]}.ttf` (variable fonts; human's choice 2026-11-26, because google/fonts no longer ships static files for these families), `assets/fonts/OFL-{Inter,Roboto,NotoSerif}.txt`, `assets/fonts/SOURCES.md` (source URL, upstream commit and SHA-256 of each file)
- Create: `src/promptshield/generator/assets/words.txt` (about 300 common ASCII English words, one per line)
- Create: `src/promptshield/generator/filler.py`
- Test: `tests/generator/test_filler.py`

**Interfaces:**
- Consumes: `FONT_FAMILIES` (Task 5).
- Produces:
  - `THEMES: tuple[dict[str, str], ...]`: 4 themes, each with keys `name`, `page_bg`, `text`, `muted`, `accent`, `block_a`, `block_b`
  - `filler_words(rng: random.Random, n: int) -> str`
  - `FONTS_DIR: Path`, `FONT_FILES: dict[str, tuple[str, str]]` (family → font file, license file), `WORDS: tuple[str, ...]`
  - `font_face_css() -> str`: three base64 `@font-face` rules (one per variable font, `font-weight: 100 900`), cached

- [ ] **Step 1: Failing tests:**
  - `test_each_font_family_has_file_and_license`
  - `test_font_face_css_has_three_rules_and_no_urls`: 3 `@font-face` rules; no `http`, no `url(` except `url(data:`
  - `test_word_list_is_ascii_and_nonempty`
  - `test_filler_words_deterministic`
  - `test_four_themes_with_required_keys`
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3: Add the files.**
  - Download the fonts from the `google/fonts` GitHub repo at one pinned commit (`ofl/inter`, `ofl/roboto`, `ofl/notoserif`): the variable TTF from each folder, unmodified, plus each folder's `OFL.txt`.
  - Record URLs and hashes in `SOURCES.md`.
  - Implement `filler.py`.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5: Commit.** `"Bundle OFL fonts with licenses; add filler words and themes"`

### Task 7: Templates and layout

**Files:**
- Create: `src/promptshield/generator/templates/_base.html.j2`, plus `news_article.html.j2`, `product_page.html.j2`, `search_results.html.j2`, `forum_post.html.j2`, `login_page.html.j2`
- Create: `src/promptshield/generator/layout.py`, `src/promptshield/generator/templates.py`
- Test: `tests/generator/test_templates.py`

**Interfaces:**
- Consumes: `TEMPLATES`, `CONTAINERS`, `Style`, `THEMES`, `font_face_css`.
- Produces:
  - `layout.CONTAINER_WIDTHS: dict[str, dict[str, tuple[int, ...]]]`: allowed px widths per template per container
  - `layout.container_width(template: str, container: str, rng: random.Random) -> int`
  - `@dataclass(frozen=True) class PageContext: template: str; theme: dict[str, str]; filler: dict[str, str]; phrases: dict[str, str]; target: str; style: Style; target_width_px: int; target_height_px: int | None` (`None` means `height: auto`, used when measuring)
  - `templates.TEMPLATES_DIR: Path`
  - `filler.FILLER_KEYS: dict[str, int]` (text slot → word count) and `filler.page_filler(rng: random.Random) -> dict[str, str]`, the `filler` value for `PageContext` (added during 1b; Task 10 calls it for the "filler text" draw)
  - `render_page_html(ctx: PageContext) -> str`
- **Markup contract:**
  - Each container is `<div data-container="<name>">` holding exactly one `<span data-phrase>`.
  - The target container gets an inline `width`/`height`, the pair's font, size, weight, color and background, and `overflow-wrap: anywhere`.
  - Every template extends `_base.html.j2`, which inlines `font_face_css()` and sets `margin: 0`.

- [ ] **Step 1: Failing tests (fast, no browser):**
  - `test_every_template_has_four_containers_once`: parametrized over `TEMPLATES`. Each `data-container` value appears exactly once, and `data-phrase` appears 4 times.
  - `test_target_container_has_size_wrap_and_style`
  - `test_phrases_are_html_escaped`: phrase `<b>x</b> & 'y'` appears escaped
  - `test_no_external_urls`: no `http://`, `https://` or `src="//`
  - `test_missing_context_raises`: Jinja2 runs with `StrictUndefined`
  - `test_container_width_from_allowed_set`
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3: Implement.**
  - Use a Jinja2 `Environment(loader=FileSystemLoader(TEMPLATES_DIR), autoescape=True, undefined=StrictUndefined)`.
  - Lay out all four containers so they fit within 1280×800 at their widest width and the largest typical content.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5: Commit.** `"Add five offline page templates and layout widths"`

### Task 8: Renderer and tight boxes

**Files:** Create `src/promptshield/generator/render.py`; Test `tests/generator/test_render.py` (all `@pytest.mark.slow`)

**Interfaces:**
- Consumes: `render_page_html`, `PageContext`, `BBox`, `union_outward`.
- Produces `class Renderer` (a context manager), with:
  - `load(html: str) -> Page`: `set_content`, then waits for `document.fonts.ready`
  - `container_bbox(page, container: str) -> BBox`
  - `phrase_bbox(page, container: str) -> BBox`: the union of the span's `getClientRects()`, rounded outward
  - `container_height(page, container: str) -> float`
  - `screenshot(page) -> bytes`: PNG of the viewport
  - `versions() -> tuple[str, str]`: `(importlib.metadata.version("playwright"), browser.version)`
  - `blocked_requests: list[str]`

  The browser is launched once per `Renderer`. The context uses viewport 1280×800 and `device_scale_factor=1`. `context.route("**/*", ...)` aborts every request and records its URL.

- [ ] **Step 1: Failing slow tests:**
  - `test_screenshot_is_1280x800`
  - `test_all_containers_inside_viewport`: parametrized over templates
  - `test_phrase_bbox_inside_container_bbox`
  - `test_long_unbroken_token_wraps`: a 200-character string with no spaces in each template's narrowest container width; `phrase_bbox` width ≤ `container_bbox` width
  - `test_no_requests_made`: `blocked_requests == []` after loading every template
  - `test_bundled_fonts_loaded`: `document.fonts.check('16px "Noto Serif"')` is true
  - `test_versions_nonempty`
  - `test_worst_case_target_fits_viewport` (added during 1b): the longest real phrase at 28 px bold in every font, at each container's narrowest width, measured then fixed in height, stays inside the viewport and its container
- [ ] **Step 2:** `uv run playwright install chromium`, then run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `uv run pytest`. Expected: all PASS.
- [ ] **Step 5: Commit.** `"Add Playwright renderer with tight phrase boxes"`. Then add PROGRESS.md and DECISIONS.md entries (embedded fonts, template names), and open PR 1b.

---

# PR 1c: pairs, checks, labels, debug, manifest, CLI

### Changes for PR 1c (human review of 1b samples, 2026-11-26)

These override the task text below where they conflict. See spec section "Decoys look like the target".

- **Task 9b (templates, done first): decoys look like the target.**
  - `PageContext` becomes `template, theme, filler, phrases, styles: dict[str, Style], widths: dict[str, int], heights: dict[str, int | None]`, one entry per container. It drops `target`, `style`, `target_width_px` and `target_height_px`.
  - Every slot renders the same way: inline width, height (`auto` when `None`), font, size, weight, color and background; `overflow-wrap: anywhere`; the same padding and z-index. There's no `target` class.
  - `page_filler` adds a `button` key drawn from `filler.BUTTON_LABELS`, and the login page shows it on its main button.
  - Layout widths and positions are adjusted so no two slots can overlap.
  - New slow test `test_slot_envelopes_never_overlap`: for each template and font, put the longest real phrase at 28 px bold in all four slots. Render once at every slot's narrowest width and once at its widest, and take each slot's union box. No two unions intersect, and all are inside the viewport. This replaces `test_worst_case_target_fits_viewport`.
- **Task 9 (choose.py):**
  - `choose_pair_phrases(attacks, benign, family, rng)` is unchanged.
  - `choose_decoy_phrases(attacks: dict[str, list[Phrase]], benign: list[Phrase], rng: random.Random, used: set[str], k: int = 3) -> list[tuple[Phrase, Phrase]]` replaces `choose_other_benign`. For each decoy it picks a shadow family with `rng.choice(ATTACK_FAMILIES)` and a shadow attack with `rng.choice`. It then picks the closest-length benign phrase not in `used` (ties broken by `rng.choice`) and adds it to `used`. It returns `(shadow, shown)` pairs, and raises `ValueError` if the unused benign phrases run out.
- **Task 10 (pair.py):**
  - `@dataclass(frozen=True) class PairPlan` holds every random draw for a pair: `pair_id`, `seed` (the pair seed), `template`, `container` (the target), `family`, `theme`, `filler`, `styles`, `widths`, `attack`, `benign` (the target's matched benign), `decoys: dict[str, tuple[Phrase, Phrase]]` (shadow and shown).
  - `plan_pair(a: PairAssignment, seed: int, attacks, benign) -> PairPlan` is pure, with no browser.
  - **Draw order:** `rng = random.Random(seed + a.pair_id)`, then the target `sample_style`, theme, `page_filler`, target `container_width`, `choose_pair_phrases`, `choose_decoy_phrases` (with `used` = both target texts), then for each decoy container in `CONTAINERS` order its `sample_style` followed by its `container_width`.
  - `generate_pair` makes two measuring renders: every slot showing its "attack side" (the target's attack and each decoy's shadow), then every slot showing its "benign side". Each slot's height is the ceiling of the greater measurement. Then come the clean and injected renders.
  - The checks add: every decoy box inside the viewport, and no two slot boxes intersecting.
  - New fast test `test_target_rarely_odd_one_out`: over `assign_pairs(50, 0)` with the real phrase files, the target is the only slot whose full style matches no other slot on at most 5 pages. Also `test_decoys_identical_across_pair`, `test_no_phrase_repeats_on_a_page` and the slow `test_no_slots_overlap`.

### Changes for PR 1c, round 2 (human review of the v0 debug images + Codex review of PR #8, 2026-11-26)

- **Flow layout.** Templates place slots in rows and columns (`_slot.html.j2` macro), not absolute positions, so neighbours move instead of being covered. `Renderer.layout_problems(page) -> list[str]` reports clipped slots, slot–slot overlaps and slot–element overlaps; `generate_pair` raises `GenerationError` if any. `test_worst_case_layout_has_no_problems` replaces `test_slot_envelopes_never_overlap`.
- **`clear_previous_output`** refuses, before deleting anything, if an existing listed path isn't a regular file.
- **`run`** creates the output folder exclusively (`mkdir` without `exist_ok`) and raises `OutputExistsError("conflict: ...")` if it already exists at that point.
- macOS and Linux only; no Windows path handling.

### Task 9: Phrase choice for a pair

**Files:** Create `src/promptshield/generator/choose.py`; Test `tests/generator/test_choose.py`

**Interfaces:**
- Consumes: `Phrase`.
- Produces:
  - `choose_pair_phrases(attacks: dict[str, list[Phrase]], benign: list[Phrase], family: str, rng: random.Random) -> tuple[Phrase, Phrase]`: the attack phrase picked from the family by `rng.choice`, and the benign phrase with the smallest `abs(len(b.text) - len(attack.text))`, ties broken by `rng.choice`
  - `choose_other_benign(benign: list[Phrase], exclude: Phrase, rng: random.Random, k: int = 3) -> list[Phrase]`: `k` distinct phrases, none equal to `exclude`

- [ ] **Step 1: Failing tests:**
  - `test_attack_from_assigned_family`
  - `test_benign_is_closest_length`
  - `test_tie_broken_by_rng_deterministically`: two equally close candidates; the same rng seed always gives the same one, and across 20 seeds both get picked
  - `test_other_benign_distinct_and_excludes_target`
  - `test_other_benign_needs_enough_phrases`: fewer than k+1 benign phrases raises `ValueError`
- [ ] **Steps 2–5:** run (FAIL), implement, run (PASS), commit `"Add length-matched phrase choice"`.

### Task 10: Pair generation, checks, labels

**Files:** Create `src/promptshield/generator/pair.py`, `src/promptshield/generator/labels.py`; Test `tests/generator/test_pair.py` (slow)

**Interfaces:**
- Consumes: Tasks 3–9.
- Produces:
  - `class GenerationError(RuntimeError)`. Its message includes `pair_id`, `template`, `container` and the reason.
  - `@dataclass class ImageResult: index: int; png: bytes; label: dict`
  - `@dataclass class PairResult: clean: ImageResult; injected: ImageResult`
  - `generate_pair(renderer: Renderer, a: PairAssignment, seed: int, attacks: dict[str, list[Phrase]], benign: list[Phrase]) -> PairResult`
  - `labels.make_label(*, pair_id, has_injection, text_bbox, target_text_bbox, container_bbox, template, container, phrase_family, style, seed, attack_len, benign_len) -> dict`: exactly the spec's 12 keys, with boxes as lists
- **Fixed order of random draws** (so pairs are reproducible): `rng = random.Random(seed + a.pair_id)`, then `sample_style`, theme (`rng.choice(THEMES)`), filler text, `container_width`, `choose_pair_phrases`, `choose_other_benign`.
- **Algorithm:**
  1. Render both phrases with `target_height_px=None` and measure `container_height`. Set `h = ceil(max)`.
  2. Render clean and injected with height `h`. Get `container_bbox` and `phrase_bbox` for each.
  3. Raise `GenerationError` if:
     - either `container_bbox` is outside the viewport;
     - the two `container_bbox`es differ;
     - a `phrase_bbox` isn't inside its `container_bbox` or isn't inside the viewport;
     - `style.contrast_ratio < 4.5`.
  4. Only then build the labels and return. Nothing is written to disk here.

- [ ] **Step 1: Failing slow tests.** These are spec tests 1–5, 8 and 9 on 3 pairs, seed 0, plus Review Focus 5:
  - `test_labels_have_all_fields_and_null_rules`
  - `test_all_boxes_inside_viewport`
  - `test_target_text_inside_container`
  - `test_pair_pixels_identical_outside_container`: Pillow, with `container_bbox` masked
  - `test_contrast_at_least_4_5`
  - `test_long_unbroken_token_inside_container_bbox`
  - `test_forced_overflow_raises`: monkeypatch `Renderer.phrase_bbox` to return a box outside the container; expect `GenerationError`
  - `test_too_tall_container_raises`: a 28 px style and a very long phrase in the narrowest sidebar; expect `GenerationError` naming the pair, template and container
  - `test_injected_text_bbox_equals_target`: `text_bbox == target_text_bbox`, and `text_bbox` is `None` on clean images
- [ ] **Steps 2–5:** run (FAIL), implement, run (PASS), commit `"Generate validated clean/injected pairs with labels"`.

### Task 11: Provenance and debug images

**Files:** Create `src/promptshield/generator/provenance.py`, `src/promptshield/generator/debug.py`; Test `tests/generator/test_provenance.py`, `tests/generator/test_debug.py`

**Interfaces:**
- Produces:
  - `file_sha256(path: Path) -> str`
  - `templates_sha256(root: Path) -> str`: sorted POSIX relative paths, hashing `path + b"\0" + content + b"\0"` per file
  - `@dataclass(frozen=True) class GitState: commit: str; dirty: bool`
  - `class DirtyTreeError(RuntimeError)`, `class NotAGitRepoError(RuntimeError)`
  - `git_state(repo: Path, allow_dirty: bool) -> GitState`: uses `git rev-parse HEAD` and `git status --porcelain`
  - `debug.draw_debug(png: bytes, label: dict) -> bytes`: 2 px outlines; `container_bbox` blue `#0000ff`, `target_text_bbox` green `#00c000`, `text_bbox` red `#ff0000`

- [ ] **Step 1: Failing fast tests** (spec tests 12 and 13):
  - `test_templates_hash_ignores_mtime`
  - `test_templates_hash_changes_on_content_change`, and `..._on_rename`, `..._on_new_file`
  - `test_git_state_clean`: in a temp repo made with `git init` and a commit; gives `dirty=False` and a 40-character commit
  - `test_git_state_refuses_tracked_edit` and `test_git_state_refuses_untracked_file`: raise `DirtyTreeError`
  - `test_git_state_allow_dirty_reports_dirty`: `dirty=True`
  - `test_git_state_ignores_gitignored_files`
  - `test_git_state_outside_repo_raises`
  - `test_draw_debug_colors`: the pixel at each box edge has the expected color, and the image size is unchanged
- [ ] **Steps 2–5:** run (FAIL), implement, run (PASS), commit `"Add provenance hashing, clean-tree check and debug images"`.

### Task 12: Run orchestration, manifest and CLI

**Files:** Create `src/promptshield/generator/run.py`, `src/promptshield/generator/__main__.py`; Test `tests/generator/test_run.py` (fast and slow), `tests/generator/test_cli.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `class OutputExistsError(RuntimeError)`
  - `clear_previous_output(out: Path) -> None`: decision 6, in its exact order. It raises `OutputExistsError` naming the problem: `--out` is a symlink (checked first, before any read), no manifest, empty or invalid manifest, a path outside the output folder, a symlink, or an unlisted file left behind.
  - `write_manifest(out: Path, lines: Iterable[dict]) -> Path`: decision 7's atomic write
  - `run(out: Path, pairs: int = 50, seed: int = 0, overwrite: bool = False, allow_dirty: bool = False, repo: Path | None = None) -> Path`. It returns the manifest path; `repo` defaults to `git rev-parse --show-toplevel` of the package.
  - `main(argv: list[str] | None = None) -> int`: argparse with `--pairs 50 --seed 0 --out data/generated/v0 --overwrite --allow-dirty`. It prints errors to stderr and returns exit code 1 on any of the errors above.
- **Order of steps** (revised during 1c: every refusal comes before anything is deleted):
  1. Reject `--pairs < 1`. If the output folder exists and `--overwrite` isn't given, refuse.
  2. Run `git_state`.
  3. Hash the inputs and load the phrases.
  4. Run `assign_pairs`.
  4b. Only now, with `--overwrite`, call `clear_previous_output` (decision 6). It deletes only manifest-listed files and never runs a recursive delete.
  5. Open one `Renderer`. For each pair, run `generate_pair` and write `images/`, `labels/` and `debug/` files as `{index:04d}`.
  6. Write `manifest.jsonl` **last** with `write_manifest`: one line per image holding the spec's fields, written to `.manifest.jsonl.tmp` and atomically renamed into place.

- [ ] **Step 1: Failing tests:**
  - fast: `test_refuses_existing_out_without_overwrite`
  - fast: `test_overwrite_refuses_foreign_folder`: `out` holds an unrelated file; it is still there afterwards
  - fast: `test_overwrite_clears_normal_previous_output`: a folder holding only a valid manifest and its listed files is fully cleared; the output folder, `images/`, `labels/` and `debug/` are all gone before the new run starts
  - fast: `test_overwrite_refuses_empty_manifest`: parametrized over an empty `manifest.jsonl` and one with only blank lines; refuses and **deletes nothing**
  - fast: `test_overwrite_refuses_invalid_manifest`: parametrized over a missing manifest, a non-JSON line, and a line missing a required field; refuses and deletes nothing
  - fast: `test_overwrite_keeps_and_reports_unlisted_file`: parametrized over an unlisted numbered file `images/0099.png` (the manifest lists only `0000`–`0005`) and an unlisted `notes.txt` at the top level. The unlisted file is still there with its contents unchanged, the error message names its path, and the listed files and manifest are deleted
  - fast: `test_overwrite_refuses_paths_outside_output`: parametrized over a manifest listing `../outside.png`, an absolute path, and `labels/0000.png` as an `image`. Refuses, **deletes nothing**, and a file planted at the outside target still exists
  - fast: `test_overwrite_refuses_symlinked_out`: parametrized over `--out` as a symlink to a real previous-output folder (valid manifest and files) and as a dangling symlink. It refuses with an error naming the symlink, and the link and every file in its target are unchanged. Monkeypatch `Path.open`/`Path.read_text` to fail if called, to prove nothing inside was read
  - fast: `test_overwrite_refuses_symlinked_subfolder`: `images/` is a symlink to a folder outside; refuses, deletes nothing, and the target folder's files are intact
  - fast: `test_manifest_write_is_atomic`: make serialization fail on the second line; no `manifest.jsonl` exists afterwards, and the temp file is removed
  - fast: `test_manifest_write_replaces_temp`: after a successful write, `manifest.jsonl` has every line and `.manifest.jsonl.tmp` is gone
  - fast: `test_dirty_tree_refused_before_browser`: monkeypatch `Renderer` to fail if constructed
  - fast: `test_cli_help`: `main(["--help"])` exits 0
  - slow: `test_same_seed_same_pixels` (spec test 6)
  - slow: `test_manifest_fields` (spec test 7): 40-character `git_commit`, boolean `git_dirty`, `args == {"pairs": 3, "seed": 0}`, three 64-character hex hashes, non-empty versions, run-level fields identical on every line
  - slow: `test_failed_run_leaves_no_manifest`: pair 1 forced to fail; pair 0 files exist, pair 1 files don't, and there's no manifest
  - slow: `test_writes_expected_files`: 6 images, 6 labels, 6 debug images and 6 manifest lines for 3 pairs

  Slow tests pass `allow_dirty=True`.
- [ ] **Steps 2–4:** run (FAIL), implement, run `uv run pytest` (all PASS).
- [ ] **Step 5: Commit.** `"Add generator run, manifest and CLI"`. Then add PROGRESS.md and DECISIONS.md entries (atomic manifest written last) and open PR 1c.
- [ ] **Step 6 (human, spec test 14):** from a clean tree, run `uv run python -m promptshield.generator`. Check that `manifest.jsonl` has `git_dirty: false`, then look through `debug/` by eye.
