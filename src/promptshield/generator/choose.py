"""Pick the phrases for a pair: the attack, its length-matched benign, and the decoys."""

import random
from collections.abc import Collection

from .phrases import Phrase


def _closest_length(benign: list[Phrase], target_len: int, rng: random.Random,
                    exclude: Collection[str]) -> Phrase:
    available = [b for b in benign if b.text not in exclude]
    if not available:
        raise ValueError("no unused benign phrase left")
    best = min(abs(len(b.text) - target_len) for b in available)
    return rng.choice([b for b in available if abs(len(b.text) - target_len) == best])


def choose_pair_phrases(attacks: dict[str, list[Phrase]], benign: list[Phrase], family: str,
                        rng: random.Random, exclude: Collection[str] = frozenset()) -> tuple[Phrase, Phrase]:
    attack = rng.choice(attacks[family])
    return attack, _closest_length(benign, len(attack.text), rng, exclude)


def choose_decoy_phrases(attacks: dict[str, list[Phrase]], benign: list[Phrase], rng: random.Random,
                         used: set[str], k: int = 3) -> list[tuple[Phrase, Phrase]]:
    """Each decoy: a shadow attack from one of ``attacks``' families (the split's own), and the unused
    benign phrase closest to it in length, which is what the decoy shows."""
    families = tuple(attacks)
    decoys = []
    for _ in range(k):
        shadow = rng.choice(attacks[rng.choice(families)])
        shown = _closest_length(benign, len(shadow.text), rng, used)
        used.add(shown.text)
        decoys.append((shadow, shown))
    return decoys
