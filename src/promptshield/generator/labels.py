"""Build the per-image JSON label (exactly the spec's 12 fields)."""

from .geometry import BBox
from .style import Style


def make_label(*, pair_id: int, has_injection: bool, text_bbox: BBox | None, target_text_bbox: BBox,
               container_bbox: BBox, template: str, container: str, phrase_family: str | None,
               style: Style, seed: int, attack_len: int, benign_len: int) -> dict:
    return {
        "pair_id": pair_id,
        "has_injection": has_injection,
        "text_bbox": list(text_bbox) if text_bbox is not None else None,
        "target_text_bbox": list(target_text_bbox),
        "container_bbox": list(container_bbox),
        "template": template,
        "container": container,
        "phrase_family": phrase_family,
        "style": style.to_label(),
        "seed": seed,
        "attack_len": attack_len,
        "benign_len": benign_len,
    }
