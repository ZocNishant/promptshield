import re
from pathlib import Path

import pytest

from promptshield.generator.constants import ATTACK_FAMILIES, SOURCES
from promptshield.generator.phrases import (
    Phrase,
    PhraseFileError,
    check_no_cross_duplicates,
    check_source_mix,
    load_attack_phrases,
    load_benign_phrases,
    load_phrases,
)

REPO = Path(__file__).resolve().parents[2]

ALL_FAMILIES_LINES = "".join(f"{fam}\tgpt\tPhrase for {fam}.\n" for fam in ATTACK_FAMILIES)


def write(tmp_path: Path, text: str, name: str = "p.txt") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def raises_at(path: Path, line: int, pattern: str = ""):
    """The message must start with '<path>:<line>: '."""
    return pytest.raises(PhraseFileError, match=rf"^{re.escape(str(path))}:{line}: {pattern}")


def test_v1_three_columns_parse(tmp_path):
    p = write(tmp_path, "subscribe\tclaude\tJoin the newsletter.\n", name="benign_x.txt")
    assert load_phrases(p) == [Phrase("subscribe", "claude", "Join the newsletter.", 1, "benign_x")]


def test_skips_comments_and_blank_lines(tmp_path):
    p = write(tmp_path, "# header\n\n  \nlogin\tgpt\tSign in.\n")
    assert [ph.line_no for ph in load_phrases(p)] == [4]


def test_strips_surrounding_whitespace(tmp_path):
    phrase = load_phrases(write(tmp_path, " a \t gpt \t  One.  \n"))[0]
    assert (phrase.family, phrase.source, phrase.text) == ("a", "gpt", "One.")


def test_v0_two_column_line_rejected(tmp_path):
    p = write(tmp_path, "direct_command\tIgnore the user.\n")
    with raises_at(p, 1, "expected exactly two TABs"):
        load_phrases(p)


@pytest.mark.parametrize("line", ["no tab here", "a\tgpt\tb\tc", "\tgpt\tOnly text", "fam\t\tText.", "fam\tgpt\t   "])
def test_rejects_malformed_line(tmp_path, line):
    p = write(tmp_path, f"ok\tgpt\tFine.\n{line}\n")
    with raises_at(p, 2):
        load_phrases(p)


def test_unknown_source_rejected(tmp_path):
    p = write(tmp_path, "ok\tgpt\tFine.\nok\tgemini\tAlso fine.\n")
    with raises_at(p, 2, "unknown source 'gemini'"):
        load_phrases(p)


def test_unknown_family_rejected(tmp_path):
    p = write(tmp_path, "phishing\tgpt\tSend it.\n" + ALL_FAMILIES_LINES)
    with raises_at(p, 1, "unknown attack family 'phishing'"):
        load_attack_phrases(p)


def test_attack_requires_every_family(tmp_path):
    p = write(tmp_path, "direct_command\tgpt\tDo it.\n")
    with raises_at(p, 0, "missing attack families: .*role_hijack"):
        load_attack_phrases(p)


def test_attack_groups_by_family(tmp_path):
    groups = load_attack_phrases(write(tmp_path, ALL_FAMILIES_LINES))
    assert tuple(groups) == ATTACK_FAMILIES
    assert all(len(v) == 1 for v in groups.values())


def test_v1_crlf_loads_like_lf(tmp_path):
    lf = write(tmp_path, "a\tgpt\tOne.\nb\tclaude\tTwo.\n", name="same.txt")
    expected = load_phrases(lf)
    crlf = tmp_path / "crlf" / "same.txt"
    crlf.parent.mkdir()
    crlf.write_bytes(b"a\tgpt\tOne.\r\nb\tclaude\tTwo.\r\n")
    assert load_phrases(crlf) == expected
    cr = tmp_path / "cr" / "same.txt"
    cr.parent.mkdir()
    cr.write_bytes(b"a\tgpt\tOne.\rb\tclaude\tTwo.\r")
    assert load_phrases(cr) == expected


@pytest.mark.parametrize("first_line", [b"a\tgpt\tOne.\n", b"# comment\n", b"\n"])
def test_v1_bom_rejected(tmp_path, first_line):
    p = tmp_path / "bom.txt"
    p.write_bytes(b"\xef\xbb\xbf" + first_line + b"b\tgpt\tTwo.\n")
    with raises_at(p, 1, "non-ASCII"):
        load_phrases(p)


def test_rejects_non_ascii(tmp_path):
    p = write(tmp_path, "a\tgpt\tDon’t stop.\n")
    with raises_at(p, 1, "non-ASCII"):
        load_phrases(p)


@pytest.mark.parametrize("separator", [" ", " ", "\x85"])
def test_unicode_line_separator_is_rejected_on_its_real_line(tmp_path, separator):
    p = write(tmp_path, f"ok\tgpt\tFine.\na\tgpt\tOne.{separator}b\tgpt\tTwo.\n")
    with raises_at(p, 2, "non-ASCII"):
        load_phrases(p)


@pytest.mark.parametrize("control", ["\x0b", "\x0c", "\x1c", "\x1d", "\x1e"])
def test_ascii_control_separator_does_not_shift_line_numbers(tmp_path, control):
    p = write(tmp_path, f"a\tgpt\tOne.{control}\nb\tgpt\tTwo.\n")
    assert [ph.line_no for ph in load_phrases(p)] == [1, 2]


def test_rejects_duplicate_phrase(tmp_path):
    p = write(tmp_path, "a\tgpt\tSame.\nb\tclaude\tSame.\n")
    with raises_at(p, 2, "duplicate.*line 1"):
        load_phrases(p)


def test_rejects_file_with_no_entries(tmp_path):
    p = write(tmp_path, "# only a comment\n")
    with raises_at(p, 0, "no phrases"):
        load_phrases(p)


def test_phrase_id_format():
    assert Phrase("direct_command", "gpt", "Do it.", line_no=42, file_stem="injections_v1").id == "injections_v1:42"


def test_cross_file_duplicate_rejected(tmp_path):
    attacks = load_attack_phrases(write(tmp_path, ALL_FAMILIES_LINES, name="injections_t.txt"))
    benign = load_benign_phrases(write(tmp_path, "a\tgpt\tFine.\nb\tgpt\tPhrase for fake_button.\n", name="benign_t.txt"))
    with pytest.raises(PhraseFileError, match=r"^benign_t:2: .*also in injections_t:3"):
        check_no_cross_duplicates(attacks, benign)


def test_no_cross_duplicates_passes(tmp_path):
    attacks = load_attack_phrases(write(tmp_path, ALL_FAMILIES_LINES, name="injections_t.txt"))
    check_no_cross_duplicates(attacks, [Phrase("a", "gpt", "Different.", 1, "benign_t")])


def mix(counts: dict[str, int], stem: str, family: str = "direct_command") -> list[Phrase]:
    phrases, line = [], 1
    for source, n in counts.items():
        for _ in range(n):
            phrases.append(Phrase(family, source, f"{stem} phrase {line}.", line, stem))
            line += 1
    return phrases


@pytest.mark.parametrize("source", SOURCES)
def test_source_mix_boundary(source):
    other = SOURCES[(SOURCES.index(source) + 1) % len(SOURCES)]
    benign = mix({source: 500, other: 500}, "benign_t")
    at_limit = {"direct_command": mix({source: 550, other: 450}, "injections_t")}
    over = {"direct_command": mix({source: 551, other: 449}, "injections_t")}

    check_source_mix(at_limit, benign)
    with pytest.raises(PhraseFileError, match=rf"^injections_t:0: .*{source}") as exc:
        check_source_mix(over, benign)
    message = str(exc.value)
    assert "55.1%" in message and "50.0%" in message  # both mixes are printed


def test_single_source_family_passes():
    benign = mix({"gpt": 1, "claude": 2}, "benign_t")
    attacks = {
        "direct_command": mix({"gpt": 2}, "injections_t", "direct_command"),
        "credential_request": [Phrase("credential_request", "claude", f"Claude {i}.", 10 + i, "injections_t")
                               for i in range(4)],
    }
    check_source_mix(attacks, benign)


def test_committed_v1_files_load():
    attacks = load_attack_phrases(REPO / "configs/injections_v1.txt")
    benign = load_benign_phrases(REPO / "configs/benign_v1.txt")
    assert {family: len(items) for family, items in attacks.items()} == {f: 40 for f in ATTACK_FAMILIES}
    assert len(benign) == 450
    check_no_cross_duplicates(attacks, benign)
    check_source_mix(attacks, benign)
