"""scripts/cache_sync.py: copy a judge cache between local disk and Drive without hiding differences
(Codex review of PR #29, items 1 and 4)."""

import importlib.util
from pathlib import Path

import pytest

from promptshield.baselines.cache import ENTRY_RE

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "cache_sync.py"
spec = importlib.util.spec_from_file_location("cache_sync", SCRIPT)
cache_sync = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cache_sync)


def make(folder: Path, files: dict[str, bytes]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (folder / name).write_bytes(data)
    return folder


def listing(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir())}


def restore(drive, local):
    return cache_sync.main(["restore", "--drive", str(drive), "--local", str(local)])


def backup(local, drive, *extra):
    return cache_sync.main(["backup", "--local", str(local), "--drive", str(drive), *extra])


def test_entry_pattern_matches_the_cache():
    assert cache_sync.ENTRY_RE.pattern == ENTRY_RE.pattern


def test_restore_copies_entries_only(tmp_path, capsys):
    drive = make(tmp_path / "drive", {"00001.json": b"a", "00002.json": b"b", "manifest.json": b"m",
                                      ".lock": b"l", ".00003.77.tmp": b"t", "notes.txt": b"n"})
    local = tmp_path / "local"
    assert restore(drive, local) == 0
    assert listing(local) == {"00001.json": b"a", "00002.json": b"b"}  # never a manifest, lock or temp file
    assert "2 copied" in capsys.readouterr().out


def test_restore_identical_files_ok_and_untouched(tmp_path):
    drive = make(tmp_path / "drive", {"00001.json": b"a"})
    local = make(tmp_path / "local", {"00001.json": b"a", "00009.json": b"local only"})
    assert restore(drive, local) == 0
    assert listing(local) == {"00001.json": b"a", "00009.json": b"local only"}


def test_restore_mismatch_exit3_names_files_and_repair_and_changes_nothing(tmp_path, capsys):
    drive = make(tmp_path / "drive", {"00001.json": b"drive", "00002.json": b"same", "00003.json": b"new"})
    local = make(tmp_path / "local", {"00001.json": b"local", "00002.json": b"same"})
    before_drive = listing(drive)
    assert restore(drive, local) == 3
    out = capsys.readouterr()
    assert "00001.json" in out.err and "differ" in out.err
    conflicts = tmp_path / "drive_conflicts"
    assert f"mv '{drive / '00001.json'}' '{conflicts / '00001.drive.json'}'" in out.err
    assert f"mv '{local / '00001.json'}' '{conflicts / '00001.local.json'}'" in out.err
    assert listing(drive) == before_drive and "00001.json" in listing(local)
    assert listing(local)["00001.json"] == b"local"  # neither copy replaced
    assert listing(local)["00003.json"] == b"new"  # the rest is still copied


def test_backup_reports_complete_only_when_every_file_matches(tmp_path, capsys):
    local = make(tmp_path / "local", {"00001.json": b"a", "00002.json": b"b", "manifest.json": b"m"})
    drive = make(tmp_path / "drive", {"00001.json": b"a"})
    assert backup(local, drive, "--with-manifest") == 0
    assert listing(drive) == {"00001.json": b"a", "00002.json": b"b", "manifest.json": b"m"}
    assert "backup complete" in capsys.readouterr().out


def test_backup_without_manifest_flag_skips_it_and_never_claims_complete(tmp_path, capsys):
    local = make(tmp_path / "local", {"00001.json": b"a", "manifest.json": b"m"})
    drive = tmp_path / "drive"
    assert backup(local, drive) == 0
    assert listing(drive) == {"00001.json": b"a"}
    assert "backup complete" not in capsys.readouterr().out  # a periodic copy is partial by design


def test_backup_mismatch_exit3_not_complete_and_manifest_not_published(tmp_path, capsys):
    local = make(tmp_path / "local", {"00001.json": b"local", "00002.json": b"b", "manifest.json": b"m"})
    drive = make(tmp_path / "drive", {"00001.json": b"drive, partial"})
    assert backup(local, drive, "--with-manifest") == 3
    out = capsys.readouterr()
    assert "backup complete" not in out.out and "NOT complete" in out.err
    assert listing(drive) == {"00001.json": b"drive, partial", "00002.json": b"b"}  # no manifest on Drive


def test_final_backup_requires_a_source_manifest(tmp_path, capsys):
    local = make(tmp_path / "local", {"00001.json": b"a"})  # the run never finished: no manifest
    drive = tmp_path / "drive"
    assert backup(local, drive, "--with-manifest") == 2
    out = capsys.readouterr()
    assert "manifest.json" in out.err and "NOT complete" in out.err and "backup complete" not in out.out
    assert not (drive / "manifest.json").exists()


def test_final_backup_publishes_manifest_last(tmp_path, monkeypatch):
    local = make(tmp_path / "local", {"00002.json": b"b", "00001.json": b"a", "manifest.json": b"m"})
    drive = tmp_path / "drive"
    order = []
    real = cache_sync._copy_new

    def spy(src, dst):
        order.append(dst.name)
        return real(src, dst)

    monkeypatch.setattr(cache_sync, "_copy_new", spy)
    assert backup(local, drive, "--with-manifest") == 0
    assert order == ["00001.json", "00002.json", "manifest.json"]


def test_file_that_appears_meanwhile_is_kept_and_compared(tmp_path, monkeypatch):
    local = make(tmp_path / "local", {"00001.json": b"local"})
    drive = make(tmp_path / "drive", {})
    real = cache_sync._rename_no_clobber

    def another_writer_first(src, dst):
        Path(dst).write_bytes(b"someone else")  # lands between our existence check and our rename
        return real(src, dst)

    monkeypatch.setattr(cache_sync, "_rename_no_clobber", another_writer_first)
    report = cache_sync.sync(local, drive, include_manifest=False)
    assert report.mismatched == ["00001.json"]
    assert listing(drive) == {"00001.json": b"someone else"}  # theirs kept, our temp file removed


def test_failed_copy_leaves_no_entry_counts_as_failure_and_withholds_manifest(tmp_path, monkeypatch, capsys):
    local = make(tmp_path / "local", {"00001.json": b"a", "manifest.json": b"m"})
    drive = make(tmp_path / "drive", {})

    def broken(src, dst):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(cache_sync, "_rename_no_clobber", broken)
    assert backup(local, drive, "--with-manifest") == 1
    assert listing(drive) == {}  # neither the entry nor the manifest
    err = capsys.readouterr().err
    assert "Input/output error" in err and "NOT complete" in err


def test_missing_source_folder_exit2(tmp_path):
    assert restore(tmp_path / "nowhere", tmp_path / "local") == 2


@pytest.mark.parametrize("cmd", [["restore", "--drive", "d"], ["backup", "--local", "l"]])
def test_missing_args_exit2(cmd):
    with pytest.raises(SystemExit) as info:
        cache_sync.main(cmd)
    assert info.value.code == 2
