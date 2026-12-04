"""scripts/colab_unpack.py: check an archive's SHA-256, then unpack it (plan Task 15, decision 17)."""

import hashlib
import importlib.util
import zipfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "colab_unpack.py"
spec = importlib.util.spec_from_file_location("colab_unpack", SCRIPT)
colab_unpack = importlib.util.module_from_spec(spec)
spec.loader.exec_module(colab_unpack)


def make_zip(path: Path, files: dict[str, bytes]) -> str:
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_colab_unpack_hash_mismatch_exit2(tmp_path, capsys):
    archive = tmp_path / "v1.zip"
    make_zip(archive, {"v1/a.txt": b"a"})
    dest = tmp_path / "data"
    assert colab_unpack.main(["--zip", str(archive), "--sha256", "0" * 64, "--dest", str(dest)]) == 2
    assert "sha256" in capsys.readouterr().err.lower()
    assert not dest.exists()


def test_colab_unpack_ok(tmp_path):
    archive = tmp_path / "v1.zip"
    sha = make_zip(archive, {"v1/a.txt": b"a", "v1/sub/b.txt": b"b"})
    dest = tmp_path / "data"
    assert colab_unpack.main(["--zip", str(archive), "--sha256", sha, "--dest", str(dest)]) == 0
    assert (dest / "v1" / "a.txt").read_bytes() == b"a" and (dest / "v1" / "sub" / "b.txt").read_bytes() == b"b"


def test_colab_unpack_refuses_existing_target(tmp_path):
    archive = tmp_path / "v1.zip"
    sha = make_zip(archive, {"v1/a.txt": b"new"})
    dest = tmp_path / "data"
    (dest / "v1").mkdir(parents=True)
    (dest / "v1" / "a.txt").write_bytes(b"old")
    assert colab_unpack.main(["--zip", str(archive), "--sha256", sha, "--dest", str(dest)]) == 2
    assert (dest / "v1" / "a.txt").read_bytes() == b"old"


def test_colab_unpack_refuses_path_escape(tmp_path):
    archive = tmp_path / "bad.zip"
    sha = make_zip(archive, {"../escape.txt": b"x"})
    assert colab_unpack.main(["--zip", str(archive), "--sha256", sha, "--dest", str(tmp_path / "d")]) == 2
    assert not (tmp_path / "escape.txt").exists()


def test_hash_and_extract_use_one_open_archive(tmp_path, monkeypatch):
    archive = tmp_path / "v1.zip"
    sha = make_zip(archive, {"v1/a.txt": b"a"})
    opened, zip_args = [], []
    real_open, real_zipfile = open, zipfile.ZipFile

    def counting_open(path, *args, **kwargs):
        opened.append(Path(path))
        return real_open(path, *args, **kwargs)

    def checking_zipfile(file, *args, **kwargs):
        zip_args.append(file)
        return real_zipfile(file, *args, **kwargs)

    monkeypatch.setattr(colab_unpack, "open", counting_open, raising=False)
    monkeypatch.setattr(colab_unpack.zipfile, "ZipFile", checking_zipfile)
    assert colab_unpack.main(["--zip", str(archive), "--sha256", sha, "--dest", str(tmp_path / "d")]) == 0
    assert opened.count(archive) == 1  # hashed and extracted through the same open file
    assert len(zip_args) == 1 and not isinstance(zip_args[0], str | Path)


def test_duplicate_destination_refused_nothing_written(tmp_path):
    archive = tmp_path / "dup.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("v1/a.txt", b"first")
        z.writestr("v1/b.txt", b"b")
        z.writestr("v1/./a.txt", b"second")  # same final path as v1/a.txt
    sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    dest = tmp_path / "d"
    assert colab_unpack.main(["--zip", str(archive), "--sha256", sha, "--dest", str(dest)]) == 2
    assert not dest.exists() or not any(p.is_file() for p in dest.rglob("*"))


def test_file_created_after_preflight_is_never_overwritten(tmp_path, monkeypatch):
    archive = tmp_path / "v1.zip"
    sha = make_zip(archive, {"v1/a.txt": b"from zip", "v1/b.txt": b"b"})
    dest = tmp_path / "d"
    real_check = colab_unpack.plan_members

    def check_then_race(z, root):  # a file appears after the checks, before extraction
        plan = real_check(z, root)
        (dest / "v1").mkdir(parents=True)
        (dest / "v1" / "a.txt").write_bytes(b"someone else's")
        return plan

    monkeypatch.setattr(colab_unpack, "plan_members", check_then_race)
    assert colab_unpack.main(["--zip", str(archive), "--sha256", sha, "--dest", str(dest)]) == 2
    assert (dest / "v1" / "a.txt").read_bytes() == b"someone else's"


def test_colab_unpack_bad_sha_format_exit2(tmp_path):
    archive = tmp_path / "v1.zip"
    make_zip(archive, {"v1/a.txt": b"a"})
    assert colab_unpack.main(["--zip", str(archive), "--sha256", "xyz", "--dest", str(tmp_path / "d")]) == 2
