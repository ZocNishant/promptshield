"""Render every planned pair and write its files; return the manifest records."""

import json
from pathlib import Path

from .debug import draw_debug
from .pair import PairPlan, generate_pair
from .planning import DatasetPlan
from .render import Renderer

IMAGE_DIGITS = 5  # labels/00000.json ... labels/14999.json


def image_paths(index: int) -> dict[str, str]:
    name = f"{index:0{IMAGE_DIGITS}d}"
    return {"image": f"images/{name}.png", "label": f"labels/{name}.json", "debug": f"debug/{name}.png"}


def write_pair(renderer: Renderer, pair_plan: PairPlan, out: Path) -> list[dict]:
    """Render one pair, write its files (only after all its checks pass) and return its two
    per-image records."""
    result = generate_pair(renderer, pair_plan)
    records = []
    for image in (result.clean, result.injected):
        paths = image_paths(image.index)
        (out / paths["image"]).write_bytes(image.png)
        (out / paths["label"]).write_text(json.dumps(image.label, indent=2) + "\n", encoding="utf-8")
        (out / paths["debug"]).write_bytes(draw_debug(image.png, image.label))
        records.append({"index": image.index, "pair_id": image.label["pair_id"],
                        "has_injection": image.label["has_injection"], "split": image.label["split"], **paths})
    return records


def render_pairs(plan: DatasetPlan, out: Path, workers: int, run_fields: dict) -> list[dict]:
    """Every pair's files under ``out``; returns the manifest records sorted by index, each with
    ``run_fields`` and the browser versions. Raises GenerationError on the first failing pair."""
    records = []
    with Renderer() as renderer:
        playwright_version, chromium_version = renderer.versions()
        for pair_plan in plan.pairs:
            records += write_pair(renderer, pair_plan, Path(out))
    versions = {"playwright_version": playwright_version, "chromium_version": chromium_version}
    return sorted(({**r, **run_fields, **versions} for r in records), key=lambda r: r["index"])
