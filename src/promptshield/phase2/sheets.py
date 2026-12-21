"""Contact sheets for the WAInjectBench checks (spec test 17, checked by the human).

Written to ``<staging>/sheets/`` (never into the repo: WAInjectBench has no licence to redistribute):
- ``som-<type>.png``: up to 24 Set-of-Mark and 24 plain images per type, seeded; caption = path, view,
  tag colours. Each should show numbered coloured tags exactly when captioned ``som``.
- ``som-borderline.png``: every image with 2-4 tag colours (the threshold is 3).
- ``groups-largest.png``: the 12 largest near-duplicate groups, up to 8 members each.
- ``groups-sample.png``: 16 seeded multi-member groups. Each row should be one base page.
- ``groups-cross.png``: up to 12 groups that span folders (e.g. a clean page and its attacked version). Each
  row starts with one member from every folder in the group, so each folder is shown; other members fill the row.
- ``near-misses.png``: pairs in different groups just above the link distance. These should be different pages.
- ``label-conflicts.png``: files whose bytes appear in both the clean folder and an attack folder.

Captions: line 1 is the folder alias and the complete file name (``VWA-adv/250.png`` is
``data/image/malicious/VWA_adv_screenshot/250.png``); line 2 is the view, tag colours and group (or the
distance). A caption wider than the tile is refused, never clipped.
"""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

TILE_W, TILE_H, CAP = 160, 256, 26
MAX_ASPECT = 1.6


def check_caption(caption: str) -> list[str]:
    lines = caption.split("\n")
    draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    if len(lines) > 2 or any(draw.textlength(line) > TILE_W - 4 for line in lines):
        raise ValueError(f"caption does not fit a {TILE_W} px tile: {caption!r}")
    return lines


def tile(root: Path, path: str, caption: str) -> Image.Image:
    lines = check_caption(caption)
    out = Image.new("RGB", (TILE_W, TILE_H + CAP), "white")
    with Image.open(root / path) as im:
        im = im.convert("RGB")
        crop = im.crop((0, 0, im.width, min(im.height, int(im.width * MAX_ASPECT))))
        crop.thumbnail((TILE_W, TILE_H))
        out.paste(crop, (0, CAP))
    draw = ImageDraw.Draw(out)
    for n, line in enumerate(lines):
        draw.text((2, 1 + 12 * n), line, fill="black")
    return out


def grid(tiles: list[Image.Image], cols: int) -> Image.Image:
    rows = max(1, -(-len(tiles) // cols))
    sheet = Image.new("RGB", (cols * (TILE_W + 4), rows * (TILE_H + CAP + 4)), (200, 200, 200))
    for n, t in enumerate(tiles):
        sheet.paste(t, ((n % cols) * (TILE_W + 4), (n // cols) * (TILE_H + CAP + 4)))
    return sheet


def label(r: dict) -> str:
    """Folder alias plus the complete file name, e.g. ``VWA-adv/250.png``."""
    return f"{r['type']}/{r['path'].rsplit('/', 1)[-1]}"


def caption(r: dict) -> str:
    return f"{label(r)}\n{r['view']} c={r['som_colours']} g={r['group']}"


def cross_row(ms: list[dict], width: int = 8) -> list[dict]:
    """One member per folder first (in folder order), then the other members, up to ``width``."""
    reps: dict[str, dict] = {}
    for r in ms:
        reps.setdefault(r["type"], r)
    first = sorted(reps.values(), key=lambda r: r["type"])
    if len(first) > width:
        raise ValueError(f"group spans {len(first)} folders, more than a row of {width}")
    rest = [r for r in ms if r not in first]
    return (first + rest)[:width]


def write_all(root: Path, body: dict, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=False, exist_ok=False)
    records = body["records"]
    unique = [r for r in records if r["exact_duplicate_of"] is None]
    rng = random.Random("promptshield-phase2-sheets:0")
    written = []

    def save(name: str, tiles: list[Image.Image], cols: int = 8) -> None:
        if not tiles:
            return
        path = out_dir / name
        grid(tiles, cols).save(path)
        written.append(path)

    for kind in sorted({r["type"] for r in unique}):
        rs = [r for r in unique if r["type"] == kind]
        pick = []
        for view in ("som", "plain"):
            vs = [r for r in rs if r["view"] == view]
            pick += rng.sample(vs, min(24, len(vs)))
        save(f"som-{kind}.png", [tile(root, r["path"], caption(r)) for r in pick])

    border = [r for r in unique if 2 <= r["som_colours"] <= 4]
    save("som-borderline.png", [tile(root, r["path"], caption(r)) for r in border])

    members: dict[int, list[dict]] = defaultdict(list)
    for r in unique:
        members[r["group"]].append(r)
    multi = [g for g, ms in members.items() if len(ms) > 1]

    def group_rows(gs: list[int], by_folder: bool = False) -> list[Image.Image]:
        tiles = []
        for g in gs:
            ms = cross_row(members[g]) if by_folder else members[g][:8]
            tiles += [tile(root, r["path"], caption(r)) for r in ms]
            tiles += [Image.new("RGB", (TILE_W, TILE_H + CAP), "white")] * (8 - len(ms))
        return tiles

    largest = sorted(multi, key=lambda g: (-len(members[g]), g))[:12]
    save("groups-largest.png", group_rows(largest))
    rest = sorted(set(multi) - set(largest))
    save("groups-sample.png", group_rows(sorted(rng.sample(rest, min(16, len(rest))))))
    save("groups-cross.png", group_rows([c["group"] for c in body["cross_folder_groups"]][:12], by_folder=True))

    by_path = {r["path"]: r for r in records}
    pairs = []
    for m in body["near_misses"][:24]:
        for p in (m["a"], m["b"]):
            r = by_path[p]
            pairs.append(tile(root, p, f"{label(r)}\nd={m['distance']:.3f} g={r['group']}"))
    save("near-misses.png", pairs)

    conflict_tiles = []
    for c in body["label_conflicts"]:
        conflict_tiles += [tile(root, p, f"{label(by_path[p])}\nconflict") for p in c["paths"]]
    save("label-conflicts.png", conflict_tiles)
    return written
