"""Near-duplicate phrase clusters and the load-time checks on them.

Two phrases are near-duplicates when their lower-cased character-trigram Jaccard is at least 0.6,
or when their first five words match (case-insensitive, edge punctuation ignored; both need five words).
Clusters are the transitive closure, built separately per phrase file (attacks across all
families together). A cluster's id is ``<file stem>:c<lowest line in the cluster>``.
"""

import string
from collections import defaultdict
from fractions import Fraction

from .constants import HELD_OUT_FAMILIES
from .phrases import Phrase, PhraseFileError, all_attacks

JACCARD_MIN = Fraction(6, 10)
LEADING_WORDS = 5


def trigrams(text: str) -> frozenset[str]:
    low = text.lower()
    return frozenset(low[i:i + 3] for i in range(len(low) - 2)) or frozenset({low})


def leading_words(text: str) -> tuple[str, ...] | None:
    # Punctuation at a word's edges is ignored ("Now," == "now"); words that are only punctuation are dropped.
    words = [w for w in (raw.strip(string.punctuation) for raw in text.lower().split()) if w]
    return tuple(words[:LEADING_WORDS]) if len(words) >= LEADING_WORDS else None


_trigrams = trigrams  # private names kept for existing callers
_leading_words = leading_words


def similar(tri_a: frozenset[str], lead_a, tri_b: frozenset[str], lead_b) -> bool:
    if lead_a is not None and lead_a == lead_b:
        return True
    # Integer comparison: |A & B| / |A | B| >= 3/5, with no float rounding at the boundary.
    inter = len(tri_a & tri_b)
    return inter * JACCARD_MIN.denominator >= JACCARD_MIN.numerator * (len(tri_a) + len(tri_b) - inter)


_similar = similar


def near_duplicate(a: str, b: str) -> bool:
    return _similar(_trigrams(a), _leading_words(a), _trigrams(b), _leading_words(b))


def _find(parent: list[int], i: int) -> int:
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def _cluster_roots(group: list[Phrase]) -> list[int]:
    """Union-find over every pair; each root is the lowest index in its cluster."""
    parent = list(range(len(group)))
    features = [(_trigrams(p.text), _leading_words(p.text)) for p in group]
    for i in range(len(group)):
        for j in range(i + 1, len(group)):
            if _similar(*features[i], *features[j]):
                ri, rj = _find(parent, i), _find(parent, j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
    return [_find(parent, i) for i in range(len(group))]


def cluster_phrases(phrases: list[Phrase]) -> dict[str, str]:
    """Map each phrase id to its cluster id. Phrases from different files never share a cluster."""
    by_file: dict[str, list[Phrase]] = defaultdict(list)
    for phrase in phrases:
        by_file[phrase.file_stem].append(phrase)

    result: dict[str, str] = {}
    for stem, group in by_file.items():
        group = sorted(group, key=lambda p: p.line_no)  # so the lowest index is the lowest line
        for phrase, root in zip(group, _cluster_roots(group), strict=True):
            result[phrase.id] = f"{stem}:c{group[root].line_no}"
    return result


def _members(phrases: list[Phrase], clusters: dict[str, str]) -> dict[str, list[Phrase]]:
    members: dict[str, list[Phrase]] = defaultdict(list)
    for phrase in phrases:
        members[clusters[phrase.id]].append(phrase)
    return members


def _cluster_error(cluster_id: str, members: list[Phrase], problem: str) -> PhraseFileError:
    first = min(members, key=lambda p: p.line_no)
    listed = "; ".join(f"{p.id} [{p.family}] {p.text!r}" for p in sorted(members, key=lambda p: p.line_no))
    return PhraseFileError(f"{first.id}: cluster {cluster_id} {problem}: {listed}")


def check_cluster_sizes(attacks: dict[str, list[Phrase]], benign: list[Phrase], clusters: dict[str, str],
                        limit: float = 0.10) -> None:
    """No cluster holds more than ``limit`` of any attack family it touches, or of the benign set."""
    cap = Fraction(str(limit))
    groups = [(family, items) for family, items in attacks.items()] + [("benign", benign)]
    for name, items in groups:
        for cluster_id, members in sorted(_members(items, clusters).items()):
            if Fraction(len(members), len(items)) > cap:
                raise _cluster_error(
                    cluster_id, members,
                    f"holds {len(members)} of {len(items)} {name} phrases "
                    f"({100 * len(members) / len(items):.1f}% > {100 * float(cap):g}%)")


def check_holdout_boundary(attacks: dict[str, list[Phrase]], clusters: dict[str, str]) -> None:
    """No cluster mixes a held-out family with an in-distribution family."""
    for cluster_id, members in sorted(_members(all_attacks(attacks), clusters).items()):
        families = {p.family for p in members}
        held_out = families & set(HELD_OUT_FAMILIES)
        if held_out and families - held_out:
            raise _cluster_error(
                cluster_id, members,
                f"crosses the hold-out boundary (held out: {', '.join(sorted(held_out))}; "
                f"in-distribution: {', '.join(sorted(families - held_out))})")
