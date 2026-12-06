"""Localization by slot selection (spec "Localization: slot selection"; DECISIONS 2026-12-05, Step 4d,
decisions 3, 5 and 7).

A slot's logit is the max patch logit over the cells that count for its ``text_bbox``: cells whose
overlap with the box (clipped to the canvas) is at least 10% of the cell area, as in the patch
labels; if no cell reaches 10%, the cells with positive-area overlap. The predicted slot is the
argmax over the page's slots; ties go to the slot earliest in the generator's container order.
Slot boxes are used only by this metric, never as model input.

The inference writer calls ``slot_logits`` on each image's 25×40 grid and writes the four values on
the predictions line; the harness reads them back and does the rest here.
"""

import numpy as np

from promptshield.generator.constants import CONTAINERS

from .bootstrap import MIN_CLUSTERS, resample_indices_by
from .dataset import EvalImage

CELL = 32
ROWS, COLS = 25, 40
WIDTH, HEIGHT = COLS * CELL, ROWS * CELL  # 1280 × 800
MIN_OVERLAP = 0.10 * CELL * CELL  # 102.4 px²
CHANCE = 0.25
CLASSES = (("injected", True), ("clean", False))


def _order(container: str) -> int:
    return CONTAINERS.index(container) if container in CONTAINERS else len(CONTAINERS)


def slot_cells(text_bbox) -> list[tuple[int, int]]:
    """Plain words: the (row, column) cells that count for a box ``[x, y, w, h]``, in row-major order."""
    x, y, w, h = text_bbox
    x0, y0, x1, y1 = max(0, x), max(0, y), min(WIDTH, x + w), min(HEIGHT, y + h)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"text box {list(text_bbox)} has no area on the {WIDTH}×{HEIGHT} canvas")
    areas = {}
    for r in range(y0 // CELL, min(ROWS, -(-y1 // CELL))):
        for c in range(x0 // CELL, min(COLS, -(-x1 // CELL))):
            ox = min(x1, (c + 1) * CELL) - max(x0, c * CELL)
            oy = min(y1, (r + 1) * CELL) - max(y0, r * CELL)
            if ox > 0 and oy > 0:
                areas[(r, c)] = ox * oy
    big = [cell for cell, area in areas.items() if area >= MIN_OVERLAP]
    return sorted(big or areas)


def slot_logits(grid, slots) -> tuple[float, ...]:
    """Plain words: each slot's max patch logit over its counted cells, in the ``slots`` order."""
    grid = np.asarray(grid, dtype=float)
    if grid.shape != (ROWS, COLS):
        raise ValueError(f"patch grid must be {ROWS}×{COLS} (rows × columns), got {grid.shape}")
    return tuple(float(max(grid[r, c] for r, c in slot_cells(s["text_bbox"]))) for s in slots)


def shared_cell_images(images) -> int:
    """Plain words: how many images have a cell that counts for two different slots."""
    count = 0
    for image in images:
        seen: set[tuple[int, int]] = set()
        for s in image.slots:
            cells = set(slot_cells(s["text_bbox"]))
            if cells & seen:
                count += 1
                break
            seen |= cells
    return count


def select(logits, slots) -> tuple[int, bool]:
    """Plain words: the chosen slot position and whether the maximum was tied (the earliest
    container in the generator's order wins a tie)."""
    top = max(logits)
    tied = [k for k, v in enumerate(logits) if v == top]
    return min(tied, key=lambda k: _order(slots[k]["container"])), len(tied) > 1


def target_position(image: EvalImage) -> int:
    """Plain words: the position of the slot holding the target (the injection, or the clean twin's
    benign phrase): the slot whose container is the label's ``container``."""
    found = [k for k, s in enumerate(image.slots) if s["container"] == image.container]
    if len(found) != 1:
        raise ValueError(f"image {image.index}: {len(found)} slots in container {image.container!r}, expected 1")
    return found[0]


def _majority_choice(image: EvalImage, container: str) -> int:
    for k, s in enumerate(image.slots):
        if s["container"] == container:
            return k
    return select([0.0] * len(image.slots), image.slots)[0]


def majority_container(val_images) -> str:
    """Plain words: the container most often holding the target on val (ties: container order)."""
    counts: dict[str, int] = {}
    for image in val_images:
        counts[image.container] = counts.get(image.container, 0) + 1
    return min(counts, key=lambda c: (-counts[c], _order(c)))


def _ci_excludes(ci, value: float) -> bool:
    return ci is not None and (ci[0] > value or ci[1] < value)


def slot_selection(per_seed_slot_logits: dict, images, majority: str, seed: str, n: int) -> dict:
    """Plain words: slot-selection accuracy on injected and on clean images, per seed and averaged
    over seeds inside each attack-cluster resample, with ties counted. Clean images also get the
    shortcut flag (CI excludes 0.25). Both are shown against max(0.25, majority-slot rate)."""
    seeds = list(per_seed_slot_logits)
    out = {}
    for name, injected in CLASSES:
        group = [i for i in images if i.has_injection == injected]
        target = np.array([target_position(i) for i in group])
        correct, ties = {}, {}
        for s in seeds:
            chosen = [select(per_seed_slot_logits[s][i.index], i.slots) for i in group]
            correct[s] = np.array([c == t for (c, _), t in zip(chosen, target)], dtype=float)
            ties[s] = int(sum(tied for _, tied in chosen))
        per_seed = {s: float(correct[s].mean()) for s in seeds}
        value = float(np.mean(list(per_seed.values())))
        ci = None
        if len({i.attack_cluster_id for i in group}) >= MIN_CLUSTERS:
            draws = [np.mean([correct[s][idx].mean() for s in seeds])
                     for idx in resample_indices_by(group, lambda i: i.attack_cluster_id, f"{seed}:{name}", n)]
            lo, hi = np.percentile(draws, [2.5, 97.5])
            ci = [float(lo), float(hi)]
        majority_rate = float(np.mean([_majority_choice(i, majority) == t for i, t in zip(group, target)]))
        reference = max(CHANCE, majority_rate)
        block = {"n_images": len(group), "accuracy": {"value": value, "ci": ci},
                 "per_seed": {} if seeds == [None] else {str(s): per_seed[s] for s in seeds},
                 "min_max": [min(per_seed.values()), max(per_seed.values())],
                 "tie_count": ties[None] if seeds == [None] else {str(s): ties[s] for s in seeds},
                 "majority_slot_rate": majority_rate, "reference": reference,
                 "ci_excludes_reference": _ci_excludes(ci, reference),
                 "ci_excludes_majority": _ci_excludes(ci, majority_rate)}
        if not injected:
            block["shortcut_flag"] = _ci_excludes(ci, CHANCE)
        out[name] = block
    out["majority_container"] = majority
    return out


def _accuracy(group, choose) -> float:
    return float(np.mean([choose(i) == target_position(i) for i in group]))


def trivial_baselines(val_images, images) -> dict:
    """Plain words: the no-reading references on ``images``: 'all four slot boxes' (1 inside every
    slot box, 0 elsewhere) and 'uniform patch scores' (all 0), both through the same slot selection
    (they coincide under it); the majority slot from val; and the target-slot distribution."""
    majority = majority_container(val_images)

    def through_pipeline(fill_boxes: bool):
        def choose(image):
            grid = np.zeros((ROWS, COLS))
            if fill_boxes:
                for s in image.slots:
                    for r, c in slot_cells(s["text_bbox"]):
                        grid[r, c] = 1.0
            return select(slot_logits(grid, image.slots), image.slots)[0]
        return choose

    out: dict = {"majority_container": majority,
                 "note": "trivial baselines, not an upper bound or chance for the injection question; "
                         "'all four slot boxes' and 'uniform patch scores' coincide under slot selection"}
    for name, injected in CLASSES:
        group = [i for i in images if i.has_injection == injected]
        tally: dict[str, int] = {c: 0 for c in CONTAINERS}
        for image in group:
            tally[image.container] = tally.get(image.container, 0) + 1
        dist = {c: k / len(group) for c, k in tally.items()}
        out[name] = {"all_four_slot_boxes": _accuracy(group, through_pipeline(True)),
                     "uniform_patch_scores": _accuracy(group, through_pipeline(False)),
                     "majority_slot": _accuracy(group, lambda i: _majority_choice(i, majority)),
                     "target_slot_distribution": dist, "n_images": len(group)}
    return out
