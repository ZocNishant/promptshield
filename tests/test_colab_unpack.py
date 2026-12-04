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


def test_colab_unpack_bad_sha_format_exit2(tmp_path):
    archive = tmp_path / "v1.zip"
    make_zip(archive, {"v1/a.txt": b"a"})
    assert colab_unpack.main(["--zip", str(archive), "--sha256", "xyz", "--dest", str(tmp_path / "d")]) == 2
