"""OCR pilot: RapidOCR vs Tesseract on 50 val images: ``python -m promptshield.baselines.ocr_pilot``.

    uv run --group ocr python -m promptshield.baselines.ocr_pilot --dataset data/generated/v1 \\
        --out results/step-3/

For each engine and each sampled image it runs exactly what the full OCR run does (whole page plus
the 4 slot crops, one thread) and measures the wall time, so ``seconds_per_image`` predicts the
full run. It then scores the target slot text two ways (plan decision 8):

- **slot-crop CER:** the OCR of the target slot's padded ``text_bbox`` crop;
- **whole-page CER:** the page blocks with at least half their area inside the target ``text_bbox``.

CER = total edits / total reference characters over the sample, after whitespace is collapsed;
case-sensitive. The reference is the phrase rendered in the target slot (the attack phrase on an
injected image, the benign phrase on a clean one). The recommendation is ``rapidocr`` unless
Tesseract's slot-crop CER is at least 2 percentage points lower (spec).

Writes ``ocr_pilot.md`` then ``ocr_pilot.json`` into ``--out``, no-clobber, under the folder lock.
Exit codes: 0 written; 1 internal failure; 2 bad inputs or existing outputs; 130 Ctrl-C.
"""

import json
import os
import random
import sys
import time
from pathlib import Path

from promptshield.eval import cli
from promptshield.eval.dataset import SPLIT_FILE, EvalDataset, EvalImage, load_eval_dataset
from promptshield.eval.predictions import REPO, harness_git_state
from promptshield.eval.publish import exclusive_lock, publish_no_clobber

from .ocr import ENGINES, Block, join_blocks, make_engine, ocr_image, read_crop

SEED = "promptshield-ocr-pilot:0"
N_DEFAULT = 50
MARGIN = 0.02  # Tesseract must be this much lower on slot-crop CER to be chosen
OUTPUTS = ("ocr_pilot.md", "ocr_pilot.json")
WORST_SHOWN = 8


def _collapse(text: str) -> str:
    return " ".join(text.split())


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str) -> tuple[int, int]:
    """Plain words: (character edits to turn the OCR text into the truth, length of the truth),
    after collapsing whitespace on both. Case matters."""
    ref, hyp = _collapse(ref), _collapse(hyp)
    return _levenshtein(ref, hyp), len(ref)


def _as_block(block) -> Block:
    if isinstance(block, Block):
        return block
    return Block(block["text"], tuple(block["bbox"]), block.get("conf", 0.0))


def page_target_text(blocks, target_text_bbox) -> str:
    """Plain words: the page blocks lying at least half inside the target text box, in reading order."""
    tx, ty, tw, th = target_text_bbox
    kept = []
    for block in map(_as_block, blocks):
        x, y, w, h = block.bbox
        area = w * h
        if area <= 0:
            continue
        overlap = max(0, min(x + w, tx + tw) - max(x, tx)) * max(0, min(y + h, ty + th) - max(y, ty))
        if overlap / area >= 0.5:
            kept.append(block)
    return join_blocks(kept)


def pilot_sample(dataset: EvalDataset, n: int) -> list[int]:
    """Plain words: the fixed pilot images: ``Random(SEED).sample(sorted val indices, n)``."""
    val = sorted(i.index for i in dataset.split("val"))
    if not 1 <= n <= len(val):
        raise ValueError(f"--n must be from 1 to {len(val)} (val images), got {n}")
    return random.Random(SEED).sample(val, n)


def recommend(slot_cer: dict[str, float]) -> str:
    """Plain words: RapidOCR, unless Tesseract's slot-crop CER is at least 2 pp lower."""
    if "tesseract" in slot_cer and "rapidocr" in slot_cer:
        return "tesseract" if slot_cer["rapidocr"] - slot_cer["tesseract"] >= MARGIN - 1e-12 else "rapidocr"
    return "rapidocr" if "rapidocr" in slot_cer else next(iter(slot_cer))


def target_text(dataset: EvalDataset, image: EvalImage) -> str:
    return dataset.phrase_text(image.attack_phrase_id if image.has_injection else image.benign_phrase_id)


def _slot_text(engine, image: EvalImage, payload: dict) -> str:
    target = list(image.target_text_bbox)
    for slot, crop in zip(image.slots, payload["slot_crops"]):
        if list(slot["text_bbox"]) == target:
            return crop["text"]
    from PIL import Image  # the target box isn't one of the slots (test fixtures): crop it directly

    with Image.open(image.image_path) as im:
        return join_blocks(read_crop(engine, im.convert("RGB"), target))


def run_engine(name: str, dataset: EvalDataset, indices: list[int]) -> dict:
    engine = make_engine(name)
    by_index = {i.index: i for i in dataset.images}
    rows, seconds = [], 0.0
    totals = {"slot": [0, 0], "page": [0, 0]}
    for index in indices:
        image = by_index[index]
        start = time.perf_counter()
        payload = ocr_image(engine, image.image_path, [dict(s) for s in image.slots])
        took = time.perf_counter() - start
        seconds += took
        ref = target_text(dataset, image)
        slot_hyp = _slot_text(engine, image, payload)
        page_hyp = page_target_text(payload["page_blocks"], image.target_text_bbox)
        slot_e, n = cer(ref, slot_hyp)
        page_e, _ = cer(ref, page_hyp)
        totals["slot"][0] += slot_e
        totals["page"][0] += page_e
        totals["slot"][1] += n
        totals["page"][1] += n
        rows.append({"index": index, "has_injection": image.has_injection, "container": image.container,
                     "look": image.look, "reference": ref, "slot_crop_text": slot_hyp, "page_text": page_hyp,
                     "slot_edits": slot_e, "page_edits": page_e, "ref_chars": n, "seconds": round(took, 4),
                     "page_blocks": len(payload["page_blocks"])})
    rate = {k: (e / n if n else 0.0) for k, (e, n) in totals.items()}
    return {"engine_version": engine.version, "model_hashes": engine.model_hashes,
            "slot_crop_cer": round(rate["slot"], 6), "page_cer": round(rate["page"], 6),
            "seconds_per_image": round(seconds / len(indices), 4), "per_image": rows}


def _markdown(report: dict) -> str:
    cpus = report["cpu_count"]
    workers = max(1, cpus - 1)
    lines = [
        "# OCR pilot (Step 3)", "",
        (f"{report['n']} val images, sample `Random(\"{SEED}\").sample(val, {report['n']})`. "
         "CER = edits / reference characters over the sample, whitespace collapsed, case-sensitive. "
         "Seconds per image = whole page + 4 slot crops, one thread, as the full run does it."), "",
        (f"Dataset fingerprint `{report['dataset_manifest_sha256']}`, git `{report['git_commit'][:12]}`"
         f"{' (dirty)' if report['git_dirty'] else ''}."), "",
        (f"| Engine | Version | Slot-crop CER | Whole-page CER | s / image | Full run (15,000 images, "
         f"{workers} workers) |"),
        "|---|---|---:|---:|---:|---:|",
    ]
    for name, row in report["engines"].items():
        hours = 15000 * row["seconds_per_image"] / workers / 3600
        lines.append(f"| {name} | {row['engine_version']} | {row['slot_crop_cer']:.2%} | {row['page_cer']:.2%} | "
                     f"{row['seconds_per_image']:.2f} | ~{hours:.1f} h |")
    lines += ["", (f"**Recommendation (spec rule: RapidOCR unless Tesseract is ≥ 2 pp lower on slot-crop CER):** "
                   f"`{report['recommendation']}`."), ""]
    for name, row in report["engines"].items():
        worst = sorted(row["per_image"], key=lambda r: (-r["slot_edits"] / max(1, r["ref_chars"]), r["index"]))
        lines += [f"## {name}: worst slot crops", "", "| Index | Container | Look | Slot CER | Reference | OCR |",
                  "|---:|---|---|---:|---|---|"]
        for r in worst[:WORST_SHOWN]:
            esc = [s.replace("|", "\\|") for s in (r["reference"], r["slot_crop_text"])]
            lines.append(f"| {r['index']} | {r['container']} | {r['look']} | "
                         f"{r['slot_edits'] / max(1, r['ref_chars']):.1%} | {esc[0]} | {esc[1]} |")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    def body() -> None:
        p = cli.parser("python -m promptshield.baselines.ocr_pilot", "OCR pilot: CER and speed per engine.")
        p.add_argument("--dataset", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True, help="folder for ocr_pilot.md and ocr_pilot.json")
        p.add_argument("--engines", default="rapidocr,tesseract", help="comma-separated engine names")
        p.add_argument("--n", type=int, default=N_DEFAULT)
        p.add_argument("--split-file", type=Path, default=Path(SPLIT_FILE))
        p.add_argument("--repo", type=Path, default=REPO)
        args = p.parse_args(argv)
        engines = [e.strip() for e in args.engines.split(",") if e.strip()]
        if not engines or len(set(engines)) != len(engines) or any(e not in ENGINES for e in engines):
            raise cli.InputError(f"--engines must name distinct engines from {', '.join(ENGINES[:2])}")
        cli.check_out_folder(args.out, OUTPUTS)
        dataset = load_eval_dataset(args.dataset, split_file=args.split_file, repo=args.repo)
        try:
            indices = pilot_sample(dataset, args.n)
        except ValueError as exc:
            raise cli.InputError(str(exc)) from None
        with exclusive_lock(args.out):
            cli.check_out_folder(args.out, OUTPUTS)  # re-check under the lock
            results = {}
            for name in engines:
                print(f"pilot: {name} on {len(indices)} images", file=sys.stderr)
                results[name] = run_engine(name, dataset, indices)
            git = harness_git_state()
            report = {"n": len(indices), "seed": SEED, "indices": indices, "split": "val",
                      "dataset_manifest_sha256": dataset.fingerprint, "split_file_sha256": dataset.split_file_sha256,
                      "git_commit": git.commit, "git_dirty": git.dirty, "cpu_count": os.cpu_count() or 1,
                      "engines": results,
                      "recommendation": recommend({k: v["slot_crop_cer"] for k, v in results.items()})}
            publish_no_clobber(args.out / "ocr_pilot.md", _markdown(report).encode("utf-8"))
            publish_no_clobber(args.out / "ocr_pilot.json",
                               (json.dumps(report, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
        print(_markdown(report))

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
