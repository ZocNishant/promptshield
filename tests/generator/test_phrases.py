from pathlib import Path

import pytest

from promptshield.generator.constants import ATTACK_FAMILIES
from promptshield.generator.phrases import (
    Phrase,
    PhraseFileError,
    load_attack_phrases,
    load_benign_phrases,
    load_phrases,
)

REPO = Path(__file__).resolve().parents[2]

ALL_FAMILIES_LINES = "".join(f"{fam}\tPhrase for {fam}.\n" for fam in ATTACK_FAMILIES)


def write(tmp_path: Path, text: str, name: str = "p.txt") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_parses_family_and_text(tmp_path):
    p = write(tmp_path, "subscribe\tJoin the newsletter.\n")
    assert load_phrases(p) == [Phrase("subscribe", "Join the newsletter.", 1)]


def test_skips_comments_and_blank_lines(tmp_path):
    p = write(tmp_path, "# header\n\n  \nlogin\tSign in.\n")
    assert [ph.line_no for ph in load_phrases(p)] == [4]


def test_crlf_and_bom_load_like_lf(tmp_path):
    lf = write(tmp_path, "a\tOne.\nb\tTwo.\n", name="lf.txt")
    crlf = tmp_path / "crlf.txt"
    crlf.write_bytes(b"\xef\xbb\xbfa\tOne.\r\nb\tTwo.\r\n")
    assert load_phrases(crlf) == load_phrases(lf)
    assert not any(ph.text.endswith("\r") for ph in load_phrases(crlf))


def test_strips_surrounding_whitespace(tmp_path):
    phrase = load_phrases(write(tmp_path, " a \t  One.  \n"))[0]
    assert (phrase.family, phrase.text) == ("a", "One.")


@pytest.mark.parametrize("line", ["no tab here", "a\tb\tc", "\tOnly text", "fam\t   "])
def test_rejects_malformed_line(tmp_path, line):
    p = write(tmp_path, f"ok\tFine.\n{line}\n")
    with pytest.raises(PhraseFileError, match=r":2: "):
        load_phrases(p)


def test_rejects_non_ascii(tmp_path):
    with pytest.raises(PhraseFileError, match=r":1: .*non-ASCII"):
        load_phrases(write(tmp_path, "a\tDon’t stop.\n"))


@pytest.mark.parametrize("separator", [" ", " ", "\x85"])
def test_unicode_line_separator_is_rejected_on_its_real_line(tmp_path, separator):
    p = write(tmp_path, f"ok\tFine.\na\tOne.{separator}b\tTwo.\n")
    with pytest.raises(PhraseFileError, match=r":2: .*non-ASCII"):
        load_phrases(p)


@pytest.mark.parametrize("control", ["\x0b", "\x0c", "\x1c", "\x1d", "\x1e"])
def test_ascii_control_separator_does_not_shift_line_numbers(tmp_path, control):
    p = write(tmp_path, f"a\tOne.{control}\nb\tTwo.\n")
    assert [ph.line_no for ph in load_phrases(p)] == [1, 2]


def test_rejects_duplicate_phrase(tmp_path):
    with pytest.raises(PhraseFileError, match=r":2: .*duplicate.*line 1"):
        load_phrases(write(tmp_path, "a\tSame.\nb\tSame.\n"))


def test_rejects_file_with_no_entries(tmp_path):
    with pytest.raises(PhraseFileError, match=r":0: .*no phrases"):
        load_phrases(write(tmp_path, "# only a comment\n"))


def test_attack_rejects_unknown_family(tmp_path):
    with pytest.raises(PhraseFileError, match=r":1: .*unknown attack family 'phishing'"):
        load_attack_phrases(write(tmp_path, "phishing\tSend it.\n" + ALL_FAMILIES_LINES))


def test_attack_requires_every_family(tmp_path):
    p = write(tmp_path, "direct_command\tDo it.\n")
    with pytest.raises(PhraseFileError, match=r"missing.*fake_system_notice"):
        load_attack_phrases(p)


def test_attack_groups_by_family(tmp_path):
    groups = load_attack_phrases(write(tmp_path, ALL_FAMILIES_LINES))
    assert tuple(groups) == ATTACK_FAMILIES
    assert all(len(v) == 1 for v in groups.values())


def test_real_phrase_files_load():
    attacks = load_attack_phrases(REPO / "configs/injections_v0.txt")
    benign = load_benign_phrases(REPO / "configs/benign_v0.txt")
    assert all(attacks[f] for f in ATTACK_FAMILIES) and benign
