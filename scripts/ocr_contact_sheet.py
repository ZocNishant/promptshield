"""Draw OCR results on sampled val images in one PNG, for checking OCR by eye (spec H1).

Usage:
    uv run python scripts/ocr_contact_sheet.py --dataset data/generated/v1 --cache data/ocr/v1/rapidocr \\
        --n 20 --seed 0 --out data/ocr/v1/rapidocr-contact-seed0.png
    # before the full run: OCR the sampled images live with an engine instead of reading a cache
    uv run --group ocr python scripts/ocr_contact_sheet.py --dataset data/generated/v1 --engine rapidocr \\
        --n 20 --seed 0 --out data/ocr/v1/rapidocr-live-contact-seed0.png

Sample: ``Random("promptshield-ocr-contact:<seed>").sample(sorted val indices, n)``. Each tile is
the screenshot at half size with every page block's box (green, numbered), the target text box (red)
and the other slot text boxes (blue), next to a panel with the true target text, the OCR of the
target slot crop, and every numbered page block's text. ``--cache`` must be a finished cache (it has
a manifest) of this exact dataset. The PNG is published no-clobber; an existing file is refused.

Exit codes: 0 written; 2 bad inputs (unfinished or mismatched cache, existing output); 1 otherwise.
"""

import json
import random
import sys
import textwrap
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from promptshield.baselines.cache import CacheError, read_finished
from promptshield.baselines.ocr import ENGINES, ocr_image
from promptshield.baselines.ocr_pilot import target_text
from promptshield.eval import cli
from promptshield.eval.dataset import SPLIT_FILE, load_eval_dataset
from promptshield.eval.predictions import REPO
from promptshield.eval.publish import publish_no_clobber

SCALE = 0.5
PANEL_W = 700
WRAP = 95
LINE_H = 15
PER_ROW = 2
GREEN, RED, BLUE = (0, 170, 0), (230, 0, 0), (40, 90, 255)


def sample(dataset, n: int, seed: int) -> list[int]:
    val = sorted(i.index for i in dataset.split("val"))
    if not 1 <= n <= len(val):
        raise cli.InputError(f"--n must be from 1 to {len(val)}, got {n}")
    return random.Random(f"promptshield-ocr-contact:{seed}").sample(val, n)


def _scaled(box):
    x, y, w, h = box
    return [x * SCALE, y * SCALE, (x + w) * SCALE, (y + h) * SCALE]


def tile(image, entry: dict, truth: str, font, small) -> Image.Image:
    with Image.open(image.image_path) as im:
        shot = im.convert("RGB")
    shot = shot.resize((round(shot.width * SCALE), round(shot.height * SCALE)))
    draw = ImageDraw.Draw(shot)
    for slot in image.slots:
        if list(slot["text_bbox"]) != list(image.target_text_bbox):
            draw.rectangle(_scaled(slot["text_bbox"]), outline=BLUE, width=1)
    draw.rectangle(_scaled(image.target_text_bbox), outline=RED, width=2)
    for k, block in enumerate(entry["page_blocks"]):
        box = _scaled(block["bbox"])
        draw.rectangle(box, outline=GREEN, width=1)
        draw.text((box[0], max(0, box[1] - 9)), str(k), fill=GREEN, font=small)

    slot_text = next((c["text"] for s, c in zip(image.slots, entry["slot_crops"])
                      if list(s["text_bbox"]) == list(image.target_text_bbox)), "(target box is not a slot)")
    kind = "injected" if image.has_injection else "clean"
    lines = [f"{image.index:05d} {kind}  {image.template} / {image.container}  look={image.look}", ""]
    lines += textwrap.wrap(f"TRUTH: {truth}", WRAP) + textwrap.wrap(f"SLOT OCR: {slot_text or '(empty)'}", WRAP)
    lines.append("")
    for k, block in enumerate(entry["page_blocks"]):
        lines += textwrap.wrap(f"{k}: {block['text']}", WRAP, subsequent_indent="    ") or [f"{k}:"]
    if not entry["page_blocks"]:
        lines.append("(no page blocks)")
    height = max(shot.height, LINE_H * len(lines) + 10)
    out = Image.new("RGB", (shot.width + PANEL_W, height), "white")
    out.paste(shot, (0, 0))
    pd = ImageDraw.Draw(out)
    for i, line in enumerate(lines):
        colour = RED if line.startswith("TRUTH") else (BLUE if line.startswith("SLOT") else (0, 0, 0))
        pd.text((shot.width + 8, 5 + i * LINE_H), line, fill=colour, font=font)
    pd.rectangle([0, 0, out.width - 1, out.height - 1], outline=(120, 120, 120))
    return out


def main(argv: list[str] | None = None) -> int:
    def body() -> None:
        p = cli.parser("scripts/ocr_contact_sheet.py", "OCR boxes and text on sampled val images.")
        p.add_argument("--dataset", type=Path, required=True)
        source = p.add_mutually_exclusive_group(required=True)
        source.add_argument("--cache", type=Path, help="a finished OCR cache folder")
        source.add_argument("--engine", choices=ENGINES, help="OCR the sampled images live instead")
        p.add_argument("--n", type=int, default=20)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--out", type=Path, required=True, help="the PNG to write (never overwritten)")
        p.add_argument("--split-file", type=Path, default=Path(SPLIT_FILE))
        p.add_argument("--repo", type=Path, default=REPO)
        args = p.parse_args(argv)
        if args.out.exists() or args.out.is_symlink():
            raise cli.InputError(f"{args.out} already exists; it is never overwritten")
        if args.cache is not None:
            manifest, _ = read_finished(args.cache)
        dataset = load_eval_dataset(args.dataset, split_file=args.split_file, repo=args.repo)
        indices = sample(dataset, args.n, args.seed)
        by_index = {i.index: i for i in dataset.images}
        if args.cache is not None:
            if manifest.get("dataset_manifest_sha256") != dataset.fingerprint:
                raise CacheError(f"{args.cache} was made from dataset {manifest.get('dataset_manifest_sha256')}, "
                                 f"not {dataset.fingerprint}")
            entries = {i: json.loads((args.cache / f"{i:05d}.json").read_text(encoding="utf-8")) for i in indices}
        else:
            from promptshield.baselines.ocr import make_engine

            engine = make_engine(args.engine)
            entries = {i: ocr_image(engine, by_index[i].image_path, [dict(s) for s in by_index[i].slots])
                       for i in indices}
        font, small = ImageFont.load_default(size=12), ImageFont.load_default(size=9)
        tiles = [tile(by_index[i], entries[i], target_text(dataset, by_index[i]), font, small) for i in indices]
        width = max(t.width for t in tiles) * PER_ROW
        rows = [tiles[k:k + PER_ROW] for k in range(0, len(tiles), PER_ROW)]
        heights = [max(t.height for t in row) for row in rows]
        sheet = Image.new("RGB", (width, sum(heights)), "white")
        y = 0
        for row, h in zip(rows, heights):
            x = 0
            for t in row:
                sheet.paste(t, (x, y))
                x += t.width
            y += h
        buf = BytesIO()
        sheet.save(buf, format="PNG")
        publish_no_clobber(args.out, buf.getvalue())
        print(f"wrote {args.out} ({len(indices)} val images: {', '.join(map(str, indices))})", file=sys.stderr)

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
