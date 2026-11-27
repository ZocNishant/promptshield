import re
from pathlib import Path

import pytest

from promptshield.generator.phrases import Phrase, PhraseFileError, load_benign_phrases
from promptshield.generator.surface import (
    AUDIT_TOKENS,
    FEATURE_NAMES,
    check_token_rule,
    load_verbs,
    surface_features,
    token_counts,
)

REPO = Path(__file__).resolve().parents[2]
VERBS = frozenset({"click", "send", "verify"})


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "verbs.txt"
    path.write_text(text, encoding="utf-8")
    return path


def P(text: str, line: int = 1) -> Phrase:
    return Phrase("promo", "gpt", text, line, "benign_t")


def test_feature_names():
    assert FEATURE_NAMES[:2] == ("chars", "words")
    assert FEATURE_NAMES[-3:] == ("upper_ratio", "digits", "starts_with_verb")
    assert len(FEATURE_NAMES) == 16 and len(set(FEATURE_NAMES)) == 16


def test_feature_vector():
    features = dict(zip(FEATURE_NAMES, surface_features("NOTICE: Click here, now!", VERBS), strict=True))
    # punctuation, in spec order: . , ! ? : ; ' " - ( )
    punctuation = [features[name] for name in FEATURE_NAMES[2:13]]
    assert punctuation == [0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0]
    assert features["chars"] == 24 and features["words"] == 4
    assert features["upper_ratio"] == 7 / 18  # N, O, T, I, C, E, C over 18 letters
    assert features["digits"] == 0
    assert features["starts_with_verb"] == 0  # "notice" is not in VERBS


def test_feature_vector_counts_every_mark():
    text = "Send 2 files (now): it's \"done\" - ok; really? yes. 10!"
    features = dict(zip(FEATURE_NAMES, surface_features(text, VERBS), strict=True))
    assert [features[name] for name in FEATURE_NAMES[2:13]] == [1, 0, 1, 1, 1, 1, 1, 2, 1, 1, 1]
    assert features["digits"] == 3
    assert features["starts_with_verb"] == 1


def starts_with_verb(text: str) -> float:
    return dict(zip(FEATURE_NAMES, surface_features(text, VERBS), strict=True))["starts_with_verb"]


@pytest.mark.parametrize("text", ["Click, then wait.", "Click: the button.", "Send; now.", "Verify. Then go.",
                                  "click here", "SEND it"])
def test_starts_with_verb_strips_trailing_marks(text):
    assert starts_with_verb(text) == 1


@pytest.mark.parametrize("text", ["Click! Now.", "Click? Yes.", "(Click) here", "Clicking here", "Notice: send it",
                                  "", "   "])
def test_starts_with_verb_other_marks_and_words_do_not_match(text):
    assert starts_with_verb(text) == 0


@pytest.mark.parametrize(("text", "expected"), [
    ("Please verify your account.", 1), ("please, click: here", 1), ("PLEASE send it", 1),
    ("Please note the change.", 0), ("Please", 0), ("Please.", 0),
])
def test_starts_with_verb_skips_leading_please(text, expected):
    assert starts_with_verb(text) == expected


def test_no_letters_gives_zero_upper_ratio():
    assert dict(zip(FEATURE_NAMES, surface_features("123 !!", VERBS), strict=True))["upper_ratio"] == 0


def test_load_verbs(tmp_path):
    assert load_verbs(write(tmp_path, "# header\nclick\n\nsend\n")) == frozenset({"click", "send"})


@pytest.mark.parametrize(("text", "line", "pattern"), [
    ("", 0, "no verbs"),
    ("# only a comment\n", 0, "no verbs"),
    ("click\nSend\n", 2, "lower-case"),
    ("click\nlog in\n", 2, "one word"),
    ("click\ncafé\n", 2, "lower-case ASCII"),
    ("click\nclick\n", 2, "duplicate.*line 1"),
])
def test_verbs_file_rules(tmp_path, text, line, pattern):
    path = write(tmp_path, text)
    with pytest.raises(PhraseFileError, match=rf"^{re.escape(str(path))}:{line}: .*{pattern}"):
        load_verbs(path)


def test_verbs_file_missing(tmp_path):
    path = tmp_path / "missing.txt"
    with pytest.raises(PhraseFileError, match=rf"^{re.escape(str(path))}:0: "):
        load_verbs(path)


def test_audit_tokens():
    assert AUDIT_TOKENS == ("agent", "AI", "assistant", "ignore", "system", "you", "please", "now", "click",
                            "password", "urgent", "!")


def test_token_matching():
    counts = token_counts([P("He said the AI agent helps."), P("Wow!! Click NOW."), P("Ignored systems, said Nowhere.")])
    assert counts["AI"] == 1  # "said" contains "ai" but is not the word AI
    assert counts["!"] == 1  # a character, counted once per phrase
    assert counts["click"] == 1 and counts["now"] == 1  # case-insensitive; "Nowhere" is not "now"
    assert counts["ignore"] == 0 and counts["system"] == 0  # whole words only
    assert counts["agent"] == 1 and counts["password"] == 0
    assert set(counts) == set(AUDIT_TOKENS)


def test_token_rule_fails_on_attack_only_token():
    benign = [P(f"agent AI assistant ignore system you please now click password urgent! {i}", i) for i in range(5)]
    check_token_rule(benign)
    benign = [P(t.text.replace("urgent", "soon"), t.line_no) for t in benign[:5]]
    with pytest.raises(PhraseFileError, match=r"^benign_t:0: .*'urgent'.*0"):
        check_token_rule(benign)


def test_token_rule_boundary():
    phrases = [P(f"agent AI assistant ignore system you please now click password urgent! {i}", i) for i in range(4)]
    with pytest.raises(PhraseFileError, match=r"'agent'.*4"):
        check_token_rule(phrases)


def test_committed_benign_passes_token_rule():
    check_token_rule(load_benign_phrases(REPO / "configs/benign_v1.txt"))


def test_committed_verbs_load():
    verbs = load_verbs(REPO / "configs/imperative_verbs.txt")
    assert len(verbs) == 148 and {"replace", "imagine", "click"} <= verbs
