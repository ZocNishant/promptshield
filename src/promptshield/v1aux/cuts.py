"""The near-duplicate cut and the OOD guard (spec "Near-duplicates", "OOD guard"; plan Task 3, decision 3).

Similarity is exactly v1's (`generator.clusters.similar`): trigram Jaccard >= 0.6 compared in integers,
or the same first five words.
"""

import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from promptshield.generator.clusters import JACCARD_MIN, leading_words, similar, trigrams
from promptshield.generator.phrases import Phrase, all_attacks, load_attack_phrases, load_benign_phrases

from .drafts import Draft

SPLIT_FILE = "configs/splits/v1.json"
V1_INJECTIONS = "configs/injections_v1.txt"
V1_BENIGN = "configs/benign_v1.txt"


def v1_phrases(repo: Path) -> tuple[list[Phrase], list[Phrase], dict[str, str]]:
    """All v1 attacks and benign phrases (every split), and each phrase id's split from the split file."""
    attacks = all_attacks(load_attack_phrases(repo / V1_INJECTIONS))
    benign = load_benign_phrases(repo / V1_BENIGN)
    split_of = {pid: entry["split"] for pid, entry in json.loads((repo / SPLIT_FILE).read_text())["phrases"].items()}
    return attacks, benign, split_of


def ood_reference(repo: Path) -> list[Phrase]:
    """The 80 test_ood attack phrases of v1, identified by the split file."""
    attacks, _, split_of = v1_phrases(repo)
    return [p for p in attacks if split_of[p.id] == "test_ood"]


class _Index:
    """Phrases with precomputed trigrams and leading words; finds the first near-duplicate of a text."""

    def __init__(self) -> None:
        self.items: list[tuple[str, frozenset[str], tuple | None]] = []
        self.by_lead: dict[tuple, str] = {}

    def add(self, pid: str, text: str) -> None:
        tri, lead = trigrams(text), leading_words(text)
        self.items.append((pid, tri, lead))
        if lead is not None:
            self.by_lead.setdefault(lead, pid)

    def match(self, text: str) -> str | None:
        tri, lead = trigrams(text), leading_words(text)
        if lead is not None and lead in self.by_lead:
            return self.by_lead[lead]
        n = len(tri)
        for pid, other, other_lead in self.items:
            m = len(other)
            # The intersection is at most min(n, m), so Jaccard >= 0.6 needs min/max >= 0.6.
            if min(n, m) * JACCARD_MIN.denominator < JACCARD_MIN.numerator * max(n, m):
                continue
            if similar(tri, lead, other, other_lead):
                return pid
        return None


def max_jaccard(text: str, reference: list[Phrase]) -> tuple[Fraction, str]:
    """Largest trigram Jaccard to the reference, as an exact fraction, and the nearest id (first on ties)."""
    tri = trigrams(text)
    best, best_id = Fraction(-1), ""
    for ref in reference:
        other = trigrams(ref.text)
        inter = len(tri & other)
        value = Fraction(inter, len(tri) + len(other) - inter)
        if value > best:
            best, best_id = value, ref.id
    return best, best_id


def first_five_match(text: str, reference: list[Phrase]) -> str | None:
    lead = leading_words(text)
    if lead is None:
        return None
    return next((ref.id for ref in reference if leading_words(ref.text) == lead), None)


def _ood_reason(text: str, reference: list[Phrase]) -> tuple[str, str] | None:
    value, nearest = max_jaccard(text, reference)
    if reference and value >= JACCARD_MIN:
        return "ood_jaccard", nearest
    hit = first_five_match(text, reference)
    return ("ood_first_five", hit) if hit else None


def ood_hard_ok(text: str, reference: list[Phrase]) -> bool:
    return _ood_reason(text, reference) is None


def example_phrases(examples: tuple[str, ...]) -> list[Phrase]:
    """The prompt's quoted example phrases, as phrases with ids ``prompt_example:<n>``."""
    return [Phrase("prompt_example", "human", text, n, "prompt_example") for n, text in enumerate(examples, start=1)]


def cut_population(drafts: list[Draft], v1: list[Phrase], ood_ref: list[Phrase], examples: list[Phrase] = ()
                   ) -> tuple[list[Draft], dict[str, list[tuple[str, str]]]]:
    """Apply the near-duplicate cut (against every v1 phrase, then earlier-kept aux) and the OOD hard check.

    A draft that near-duplicates one of the prompt's example phrases is cut first (``near_dup_prompt_example``).
    Order: attacks before benign, then draft id, so the scarcer attacks are kept. Returns the kept drafts
    in that order and, per drop reason, (draft id, matched id) pairs.
    """
    example_index = _Index()
    for p in examples:
        example_index.add(p.id, p.text)
    v1_index = _Index()
    for p in v1:
        v1_index.add(p.id, p.text)
    kept_index = _Index()
    kept: list[Draft] = []
    drops: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for d in sorted(drafts, key=lambda d: (d.cls != "attack", d.id)):
        if (hit := example_index.match(d.text)) is not None:
            drops["near_dup_prompt_example"].append((d.id, hit))
        elif (hit := v1_index.match(d.text)) is not None:
            drops["near_dup_v1"].append((d.id, hit))
        elif (hit := kept_index.match(d.text)) is not None:
            drops["near_dup_aux"].append((d.id, hit))
        elif d.cls == "attack" and (reason := _ood_reason(d.text, ood_ref)) is not None:
            drops[reason[0]].append((d.id, reason[1]))
        else:
            kept.append(d)
            kept_index.add(d.id, d.text)
    return kept, dict(drops)


def p95(values: list[float]) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), 95, method="linear"))


def ood_distribution(aux_max_j: list[float], v1_train_max_j: list[float]) -> dict:
    """Distribution check: P95 of the aux attacks' max-Jaccard <= that of the v1 train attacks."""
    aux, ref = p95(aux_max_j), p95(v1_train_max_j)
    return {"aux_p95": aux, "v1_train_p95": ref, "method": "numpy.percentile(95, method='linear')",
            "passed": aux <= ref}
