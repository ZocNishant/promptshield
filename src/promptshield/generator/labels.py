"""Build the per-image JSON label: the 12 v0 fields plus the v1 fields (spec "Label")."""

from .geometry import BBox
from .style import Style


def slot_entry(*, container: str, slot_bbox: BBox, text_bbox: BBox, lines: int, style: Style) -> dict:
    """One measured slot of a page (plan decision 9: it also carries the slot's style)."""
    return {"container": container, "slot_bbox": list(slot_bbox), "text_bbox": list(text_bbox), "lines": lines,
            "style": style.to_label()}


def make_label(*, pair_id: int, has_injection: bool, text_bbox: BBox | None, target_text_bbox: BBox,
               container_bbox: BBox, template: str, container: str, phrase_family: str | None,
               style: Style, seed: int, attack_len: int, benign_len: int, split: str, attack_phrase_id: str,
               benign_phrase_id: str, attack_cluster_id: str, slots: list[dict],
               background: str = "synthetic") -> dict:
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
        "split": split,
        "attack_phrase_id": attack_phrase_id,
        "benign_phrase_id": benign_phrase_id,
        "attack_cluster_id": attack_cluster_id,
        "background": background,
        "slots": slots,
    }
