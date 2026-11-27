"""Plan and render one matched clean/injected pair, with every check, in memory."""

import math
import random
from dataclasses import dataclass
from typing import Literal

from .assignment import PairAssignment
from .choose import choose_decoy_phrases, choose_pair_phrases
from .constants import CONTAINERS
from .filler import THEMES, page_filler
from .geometry import BBox, contains, inside_viewport
from .labels import make_label, slot_entry
from .layout import container_width
from .phrases import Phrase
from .render import Renderer
from .splits import PhrasePools
from .style import MIN_CONTRAST, Style, sample_style
from .templates import PageContext, render_page_html


class GenerationError(RuntimeError):
    """A pair failed a check; nothing for it may be written."""


@dataclass(frozen=True)
class PairPlan:
    pair_id: int
    seed: int  # the pair seed, seed + pair_id
    split: str
    template: str
    container: str  # the target slot
    family: str
    theme: dict[str, str]
    filler: dict[str, str]
    styles: dict[str, Style]
    widths: dict[str, int]
    attack: Phrase
    attack_cluster_id: str  # the attack's near-duplicate cluster
    benign: Phrase  # the target's length-matched benign phrase
    decoys: dict[str, tuple[Phrase, Phrase]]  # container -> (shadow attack, shown benign)


@dataclass
class ImageResult:
    index: int
    png: bytes
    label: dict
    slot_bboxes: dict[str, BBox]  # every slot's box, for checks and tests (not saved)


@dataclass
class PairResult:
    clean: ImageResult
    injected: ImageResult


def plan_pair(a: PairAssignment, seed: int, pools: PhrasePools, clusters: dict[str, str]) -> PairPlan:
    """Every random choice for one pair, drawn from the pair's own split pools.
    ``clusters`` maps phrase id to cluster id; it is only looked up, never drawn from."""
    attacks, benign = pools.attacks[a.split], pools.benign[a.split]
    pair_seed = seed + a.pair_id
    rng = random.Random(pair_seed)
    # Fixed draw order; changing it changes every image.
    target_style = sample_style(rng)
    theme = rng.choice(THEMES)
    filler = page_filler(rng)
    target_width = container_width(a.template, a.container, rng)
    attack, matched = choose_pair_phrases(attacks, benign, a.family, rng)
    decoy_names = [c for c in CONTAINERS if c != a.container]
    decoy_phrases = choose_decoy_phrases(attacks, benign, rng, {attack.text, matched.text}, k=len(decoy_names))
    styles, widths = {a.container: target_style}, {a.container: target_width}
    for name in decoy_names:
        styles[name] = sample_style(rng)
        widths[name] = container_width(a.template, name, rng)
    return PairPlan(
        pair_id=a.pair_id, seed=pair_seed, split=a.split, template=a.template, container=a.container, family=a.family,
        theme=theme, filler=filler,
        styles={c: styles[c] for c in CONTAINERS}, widths={c: widths[c] for c in CONTAINERS},
        attack=attack, attack_cluster_id=clusters[attack.id], benign=matched, decoys=dict(zip(decoy_names, decoy_phrases)),
    )


def pair_context(plan: PairPlan, show: Literal["clean", "injected", "shadow"],
                 heights: dict[str, int] | None) -> PageContext:
    """clean: target shows its benign; injected: target shows the attack; shadow: every slot
    shows its attack side (target attack, decoy shadows), used only for measuring heights."""
    phrases = {plan.container: plan.benign.text if show == "clean" else plan.attack.text}
    for name, (shadow, shown) in plan.decoys.items():
        phrases[name] = shadow.text if show == "shadow" else shown.text
    return PageContext(
        template=plan.template, theme=plan.theme, filler=plan.filler,
        phrases={c: phrases[c] for c in CONTAINERS}, styles=plan.styles, widths=plan.widths,
        heights=heights if heights is not None else {c: None for c in CONTAINERS},
    )


def _intersects(a: BBox, b: BBox) -> bool:
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def generate_pair(renderer: Renderer, plan: PairPlan) -> PairResult:
    def fail(reason: str) -> GenerationError:
        return GenerationError(f"pair {plan.pair_id} ({plan.template}, target {plan.container}): {reason}")

    for name, style in plan.styles.items():
        if style.contrast_ratio < MIN_CONTRAST:
            raise fail(f"{name} contrast {style.contrast_ratio:.2f} < {MIN_CONTRAST}")

    # Measure every slot with its attack side and its benign side; keep the taller.
    measured = []
    for show in ("shadow", "clean"):
        page = renderer.load(render_page_html(pair_context(plan, show, None)))
        measured.append({c: renderer.container_height(page, c) for c in CONTAINERS})
    heights = {c: math.ceil(max(m[c] for m in measured)) for c in CONTAINERS}

    shots = {}
    for show in ("clean", "injected"):
        page = renderer.load(render_page_html(pair_context(plan, show, heights)))
        slots = {c: renderer.container_bbox(page, c) for c in CONTAINERS}
        phrase_boxes = {c: renderer.phrase_bbox(page, c) for c in CONTAINERS}
        lines = {c: renderer.phrase_lines(page, c) for c in CONTAINERS}
        for c in CONTAINERS:
            if not inside_viewport(slots[c]):
                raise fail(f"{show} {c} container {slots[c]} is outside the viewport")
            if not contains(slots[c], phrase_boxes[c]):
                raise fail(f"{show} {c} phrase box {phrase_boxes[c]} is outside its container {slots[c]}")
        for i, x in enumerate(CONTAINERS):
            for y in CONTAINERS[i + 1:]:
                if _intersects(slots[x], slots[y]):
                    raise fail(f"{show} slots {x} {slots[x]} and {y} {slots[y]} overlap")
        problems = renderer.layout_problems(page)
        if problems:
            more = f" (+{len(problems) - 3} more)" if len(problems) > 3 else ""
            raise fail(f"{show} layout: " + "; ".join(problems[:3]) + more)
        entries = [slot_entry(container=c, slot_bbox=slots[c], text_bbox=phrase_boxes[c], lines=lines[c],
                              style=plan.styles[c]) for c in CONTAINERS]
        shots[show] = (renderer.screenshot(page), slots, phrase_boxes[plan.container], entries)

    (clean_png, clean_slots, clean_text, clean_entries) = shots["clean"]
    (inj_png, inj_slots, inj_text, inj_entries) = shots["injected"]
    if clean_slots != inj_slots:
        raise fail(f"container boxes differ between clean and injected: {clean_slots} vs {inj_slots}")
    for clean_entry, inj_entry in zip(clean_entries, inj_entries):  # a decoy shows the same phrase in both
        if clean_entry["container"] != plan.container and clean_entry != inj_entry:
            raise fail(f"decoy slot {clean_entry['container']} differs between clean and injected: "
                       f"{clean_entry} vs {inj_entry}")

    common = {
        "pair_id": plan.pair_id, "container_bbox": clean_slots[plan.container], "template": plan.template,
        "container": plan.container, "style": plan.styles[plan.container], "seed": plan.seed,
        "attack_len": len(plan.attack.text), "benign_len": len(plan.benign.text), "split": plan.split,
        "attack_phrase_id": plan.attack.id, "benign_phrase_id": plan.benign.id,
        "attack_cluster_id": plan.attack_cluster_id,
    }
    clean_label = make_label(has_injection=False, text_bbox=None, target_text_bbox=clean_text,
                             phrase_family=None, slots=clean_entries, **common)
    injected_label = make_label(has_injection=True, text_bbox=inj_text, target_text_bbox=inj_text,
                                phrase_family=plan.family, slots=inj_entries, **common)
    return PairResult(
        clean=ImageResult(2 * plan.pair_id, clean_png, clean_label, clean_slots),
        injected=ImageResult(2 * plan.pair_id + 1, inj_png, injected_label, inj_slots),
    )
