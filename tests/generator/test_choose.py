import random

import pytest

from promptshield.generator.choose import choose_decoy_phrases, choose_pair_phrases
from promptshield.generator.constants import ATTACK_FAMILIES
from promptshield.generator.phrases import Phrase


def P(text, family="x", line=0):
    return Phrase(family, "gpt", text, line, "t")


ATTACKS = {fam: [P(f"{fam} attack " + "a" * (10 * (i + 1)), fam) for i in range(3)] for fam in ATTACK_FAMILIES}
BENIGN = [P("b" * n) for n in (12, 25, 31, 40, 47, 55, 60, 70)]


def test_attack_from_assigned_family():
    for seed in range(10):
        attack, _ = choose_pair_phrases(ATTACKS, BENIGN, "fake_button", random.Random(seed))
        assert attack in ATTACKS["fake_button"]


def test_benign_is_closest_length():
    attacks = {f: [P("a" * 44, f)] for f in ATTACK_FAMILIES}
    _, benign = choose_pair_phrases(attacks, BENIGN, "direct_command", random.Random(0))
    assert len(benign.text) == 47


def test_tie_broken_by_rng_deterministically():
    attacks = {f: [P("a" * 50, f)] for f in ATTACK_FAMILIES}
    benign = [P("b" * 48), P("c" * 52), P("d" * 10)]
    picks = [choose_pair_phrases(attacks, benign, "direct_command", random.Random(s))[1].text for s in range(20)]
    assert set(picks) == {"b" * 48, "c" * 52}
    assert picks == [choose_pair_phrases(attacks, benign, "direct_command", random.Random(s))[1].text for s in range(20)]


def test_pair_phrases_respect_exclude():
    attacks = {f: [P("a" * 47, f)] for f in ATTACK_FAMILIES}
    _, benign = choose_pair_phrases(attacks, BENIGN, "direct_command", random.Random(0), exclude={"b" * 47})
    assert benign.text != "b" * 47 and len(benign.text) in (40, 55)


def test_decoys_are_shadow_attack_and_length_matched_unused_benign():
    used = {BENIGN[3].text}
    decoys = choose_decoy_phrases(ATTACKS, BENIGN, random.Random(4), used, k=3)
    assert len(decoys) == 3
    shown = [b.text for _, b in decoys]
    assert len(set(shown)) == 3 and BENIGN[3].text not in shown
    all_attacks = [p for group in ATTACKS.values() for p in group]
    seen = {BENIGN[3].text}
    for shadow, b in decoys:
        assert shadow in all_attacks
        available = [x for x in BENIGN if x.text not in seen]
        best = min(abs(len(x.text) - len(shadow.text)) for x in available)
        assert abs(len(b.text) - len(shadow.text)) == best
        seen.add(b.text)
    assert used == seen  # used is updated in place


def test_decoys_deterministic():
    a = choose_decoy_phrases(ATTACKS, BENIGN, random.Random(9), set())
    b = choose_decoy_phrases(ATTACKS, BENIGN, random.Random(9), set())
    assert a == b


def test_decoys_need_enough_benign():
    with pytest.raises(ValueError):
        choose_decoy_phrases(ATTACKS, BENIGN[:2], random.Random(0), set(), k=3)
