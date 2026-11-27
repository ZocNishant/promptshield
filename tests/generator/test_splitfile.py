import copy
import hashlib
import json
import os
from pathlib import Path

import pytest

import promptshield.generator.run as run_module
from promptshield.generator import plan_splits
from promptshield.generator.constants import ATTACK_FAMILIES, IN_DIST_FAMILIES, SPLITS
from promptshield.generator.phrases import Phrase, load_attack_phrases, load_benign_phrases
from promptshield.generator.planning import make_plan
from promptshield.generator.provenance import GitState, file_sha256
from promptshield.generator.splitfile import (
    CANONICAL,
    COMPARED_FIELDS,
    SPLIT_FILE,
    SplitFileError,
    build_split_file,
    first_difference,
    load_split_file,
    write_split_file,
)

REPO = Path(__file__).resolve().parents[2]
INJ, BEN = REPO / "configs/injections_v1.txt", REPO / "configs/benign_v1.txt"
GIT = GitState(commit="a" * 40, dirty=False)
FIRST_BENIGN = load_benign_phrases(BEN)[0].id


@pytest.fixture(scope="module")
def canonical_plan():
    return make_plan(CANONICAL["pairs"], CANONICAL["seed"], load_attack_phrases(INJ), load_benign_phrases(BEN))


@pytest.fixture(scope="module")
def expected(canonical_plan):
    return build_split_file(canonical_plan, file_sha256(INJ), file_sha256(BEN), GIT)


@pytest.fixture(scope="module")
def planned_file(tmp_path_factory):
    """One real plan_splits run, shared by the canonical-run tests."""
    path = tmp_path_factory.mktemp("splits") / "v1.json"
    assert plan_splits.main(["--out", str(path), "--allow-dirty"]) == 0
    return path


def test_constants():
    assert SPLIT_FILE == "configs/splits/v1.json"
    assert CANONICAL == {"pairs": 7500, "seed": 0}
    assert COMPARED_FIELDS == ("pair_ids", "folds", "phrases", "injections_sha256", "benign_sha256", "pairs", "seed")


def test_build_split_file_contents(expected, canonical_plan):
    assert set(expected) == set(COMPARED_FIELDS) | {"planned_at_commit", "planned_dirty"}
    assert (expected["planned_at_commit"], expected["planned_dirty"]) == ("a" * 40, False)
    assert (expected["pairs"], expected["seed"]) == (7500, 0)
    assert {s: len(ids) for s, ids in expected["pair_ids"].items()} == {
        "train": 5400, "val": 675, "test_id": 675, "test_ood": 750}
    assert sorted(i for s in SPLITS for i in expected["pair_ids"][s]) == list(range(7500))
    assert expected["folds"] == canonical_plan.folds and set(expected["folds"]) == set(IN_DIST_FAMILIES)
    assert len(expected["phrases"]) == 240 + 450
    first_attack = load_attack_phrases(INJ)["direct_command"][0]
    entry = expected["phrases"][first_attack.id]
    assert set(entry) == {"cluster", "split"} and entry["cluster"].startswith("injections_v1:c")


def test_write_split_file_refuses_existing(tmp_path, expected):
    path = tmp_path / "deeper" / "v1.json"
    write_split_file(path, expected)  # a missing folder is created
    text = path.read_text()
    assert text == json.dumps(json.loads(text), sort_keys=True, indent=2) + "\n"
    with pytest.raises(FileExistsError):
        write_split_file(path, expected)
    assert path.read_text() == text


def _leftovers(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir())


def test_failed_write_leaves_final_path_absent(tmp_path, expected, monkeypatch):
    path = tmp_path / "splits" / "v1.json"

    def disk_full(fd):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr("promptshield.generator.splitfile.os.fsync", disk_full)
    with pytest.raises(OSError, match="No space left"):
        write_split_file(path, expected)
    assert not path.exists() and not path.is_symlink()
    assert _leftovers(path.parent) == []  # the temporary sibling is gone too
    monkeypatch.undo()
    write_split_file(path, expected)  # a retry then succeeds
    assert load_split_file(path) == expected


def test_unserializable_data_writes_nothing(tmp_path):
    path = tmp_path / "v1.json"
    with pytest.raises(TypeError):
        write_split_file(path, {"pairs": object()})
    assert _leftovers(tmp_path) == []


def test_existing_split_file_untouched_when_it_appears_during_write(tmp_path, expected, monkeypatch):
    """No clobber: a file created at the final path after the existence check survives unchanged."""
    path = tmp_path / "v1.json"
    real_fsync = os.fsync

    def someone_else_writes(fd):
        real_fsync(fd)
        if not path.exists():
            path.write_text("theirs")
    monkeypatch.setattr("promptshield.generator.splitfile.os.fsync", someone_else_writes)
    with pytest.raises(FileExistsError):
        write_split_file(path, expected)
    assert path.read_text() == "theirs"
    assert _leftovers(tmp_path) == ["v1.json"]


def test_write_split_file_refuses_symlink(tmp_path, expected):
    target = tmp_path / "target.json"
    target.write_text("mine")
    link = tmp_path / "v1.json"
    link.symlink_to(target)
    with pytest.raises(FileExistsError):
        write_split_file(link, expected)
    assert link.is_symlink() and target.read_text() == "mine"


def test_load_split_file_round_trip(tmp_path, expected):
    path = tmp_path / "v1.json"
    write_split_file(path, expected)
    assert load_split_file(path) == expected


def test_load_split_file_names_missing_field(tmp_path, expected):
    for field in (*COMPARED_FIELDS, "planned_at_commit", "planned_dirty"):
        path = tmp_path / f"{field}.json"
        path.write_text(json.dumps({k: v for k, v in expected.items() if k != field}))
        with pytest.raises(SplitFileError, match=f"missing field {field!r}"):
            load_split_file(path)


def test_load_split_file_malformed_json(tmp_path):
    path = tmp_path / "v1.json"
    path.write_text("{not json")
    with pytest.raises(SplitFileError, match="malformed"):
        load_split_file(path)


def test_canonical_mismatch_refuses(expected):
    """Changing any one compared field gives a difference that names that field."""
    changes = {
        "pair_ids": lambda d: d["pair_ids"]["train"].__setitem__(0, d["pair_ids"]["val"][0]),
        "folds": lambda d: d["folds"]["fake_button"]["test"].pop(),
        "phrases": lambda d: d["phrases"][FIRST_BENIGN].__setitem__(
            "split", "val" if d["phrases"][FIRST_BENIGN]["split"] != "val" else "train"),
        "injections_sha256": lambda d: d.__setitem__("injections_sha256", "0" * 64),
        "benign_sha256": lambda d: d.__setitem__("benign_sha256", "0" * 64),
        "pairs": lambda d: d.__setitem__("pairs", 7499),
        "seed": lambda d: d.__setitem__("seed", 1),
    }
    assert set(changes) == set(COMPARED_FIELDS)
    assert first_difference(expected, copy.deepcopy(expected)) is None
    for field, change in changes.items():
        actual = copy.deepcopy(expected)
        change(actual)
        diff = first_difference(expected, actual)
        assert diff is not None and diff.startswith(field), (field, diff)


def test_provenance_fields_not_compared(expected):
    actual = dict(expected, planned_at_commit="b" * 40, planned_dirty=True)
    assert first_difference(expected, actual) is None


# ---- plan_splits --------------------------------------------------------------------------

def test_plan_splits_writes_and_refuses_existing(tmp_path, planned_file, capsys):
    data = load_split_file(planned_file)
    assert data["pairs"] == 7500 and data["planned_dirty"] in (True, False)
    before = planned_file.read_bytes()
    assert plan_splits.main(["--out", str(planned_file), "--allow-dirty"]) == 2
    assert planned_file.read_bytes() == before
    assert "exists" in capsys.readouterr().err

    for target_exists in (True, False):
        target = tmp_path / f"target-{target_exists}.json"
        if target_exists:
            target.write_text("mine")
        link = tmp_path / f"link-{target_exists}.json"
        link.symlink_to(target)
        assert plan_splits.main(["--out", str(link), "--allow-dirty"]) == 2
        assert link.is_symlink()
        assert target.exists() is target_exists
        if target_exists:
            assert target.read_text() == "mine"


def test_plan_splits_creates_missing_folder(planned_file):
    assert planned_file.parent.is_dir()


def test_plan_splits_is_byte_identical(tmp_path, planned_file, capsys):
    again = tmp_path / "again" / "v1.json"
    assert plan_splits.main(["--out", str(again), "--allow-dirty"]) == 0
    assert again.read_bytes() == planned_file.read_bytes()
    out = capsys.readouterr().out
    assert "gate (a)" in out and "pair level overall" in out  # every number is printed


def test_plan_splits_refuses_on_gate_a_failure_writes_nothing(tmp_path, monkeypatch, capsys):
    attacks = {f: [Phrase(f, "gpt", f"Attack number {i} for {f} now!", i + 1, "inj") for i in range(10)]
               for f in ATTACK_FAMILIES}
    benign = [Phrase("promo", "gpt", f"A plain benign sentence number {i}.", i + 1, "ben") for i in range(60)]
    monkeypatch.setattr(run_module, "load_attack_phrases", lambda path: attacks)
    monkeypatch.setattr(run_module, "load_benign_phrases", lambda path: benign)
    monkeypatch.setattr(run_module, "check_phrase_sets", lambda attacks, benign: None)
    out = tmp_path / "splits" / "v1.json"
    assert plan_splits.main(["--out", str(out), "--allow-dirty"]) == 2
    assert not out.exists() and not out.parent.exists()
    assert "gate (a)" in capsys.readouterr().err


def test_plan_splits_refuses_dirty_tree(tmp_path, monkeypatch):
    from promptshield.generator.provenance import DirtyTreeError

    def dirty(repo, allow_dirty):
        raise DirtyTreeError("working tree has uncommitted changes")
    monkeypatch.setattr(plan_splits, "git_state", dirty)
    out = tmp_path / "v1.json"
    assert plan_splits.main(["--out", str(out)]) == 2
    assert not out.exists()


# ---- the canonical check in the generator -------------------------------------------------

@pytest.fixture
def no_browser(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("Renderer must not be constructed")
    monkeypatch.setattr(run_module, "render_pairs", boom)  # every browser lives in a worker it starts


def test_canonical_run_matching_file_passes(tmp_path, planned_file, no_browser):
    out = tmp_path / "out"
    prepared = run_module.prepare(out, pairs=7500, seed=0, allow_dirty=True, repo=REPO, split_file=planned_file)
    assert prepared.canonical is True and prepared.split_bytes == planned_file.read_bytes()
    assert prepared.run_fields["canonical"] is True
    assert prepared.run_fields["split_file_sha256"] == hashlib.sha256(planned_file.read_bytes()).hexdigest()
    assert not out.exists()  # planning only


def test_canonical_run_copies_split_file_before_any_image(tmp_path, planned_file, no_browser):
    out = tmp_path / "out"
    with pytest.raises(AssertionError, match="Renderer must not be constructed"):
        run_module.run(out, pairs=7500, seed=0, allow_dirty=True, repo=REPO, split_file=planned_file)
    assert (out / "splits.json").read_bytes() == planned_file.read_bytes()
    assert not any((out / "images").iterdir())


def test_canonical_run_with_changed_pair_id_refuses(tmp_path, planned_file, no_browser):
    data = load_split_file(planned_file)
    data["pair_ids"]["val"][3] += 1
    edited = tmp_path / "edited.json"
    write_split_file(edited, data)
    out = tmp_path / "out"
    with pytest.raises(SplitFileError, match=r"pair_ids\.val\[3\]"):
        run_module.prepare(out, pairs=7500, seed=0, allow_dirty=True, repo=REPO, split_file=edited)
    assert not out.exists()


def test_canonical_run_with_edited_phrase_file_refuses(tmp_path, planned_file, monkeypatch, no_browser):
    monkeypatch.setattr(run_module, "file_sha256", lambda path: "f" * 64)  # as if a phrase file had changed
    with pytest.raises(SplitFileError, match="injections_sha256"):
        run_module.prepare(tmp_path / "out", pairs=7500, seed=0, allow_dirty=True, repo=REPO,
                           split_file=planned_file)


def test_canonical_missing_file_refuses(tmp_path, no_browser):
    out = tmp_path / "out"
    with pytest.raises(SplitFileError, match="plan_splits"):
        run_module.prepare(out, pairs=7500, seed=0, allow_dirty=True, repo=REPO, split_file=tmp_path / "none.json")
    assert not out.exists()


def test_dev_run_ignores_bad_split_file(tmp_path, no_browser):
    bad = tmp_path / "v1.json"
    bad.write_text("{not json")
    prepared = run_module.prepare(tmp_path / "out", pairs=20, seed=0, allow_dirty=True, repo=REPO, split_file=bad)
    assert prepared.canonical is False and prepared.split_bytes is None
    assert prepared.run_fields["canonical"] is False and prepared.run_fields["split_file_sha256"] is None
    # A canonical seed with another N is a development run too.
    assert run_module.prepare(tmp_path / "out", pairs=20, seed=0, allow_dirty=True, repo=REPO).canonical is False
