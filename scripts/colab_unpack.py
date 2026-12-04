"""Check an archive's SHA-256, then unpack it: for Colab, before anything reads the data.

    python scripts/colab_unpack.py --zip /content/drive/MyDrive/promptshield/v1.zip \\
        --sha256 b8223315c61272d231ead79ddb26aec0f444d0a5cc092cd36dfcb3c61a115d9a --dest data/generated

The whole archive is hashed before a single file is written. Every member must unpack inside
``--dest``, and no member may already exist there: nothing is overwritten.

Exit codes: 0 unpacked; 1 internal failure; 2 bad inputs (hash mismatch, malformed --sha256, a
member outside --dest or already present, missing archive).
"""

import argparse
import hashlib
import re
import sys
import zipfile
from pathlib import Path


class InputError(ValueError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def unpack(archive: Path, expected: str, dest: Path) -> int:
    """Plain words: refuse unless the archive's hash is ``expected``; then extract it into ``dest``,
    refusing any member that would land outside ``dest`` or on an existing path. Returns the count."""
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise InputError("--sha256 must be 64 lower-case hex characters")
    if not archive.is_file():
        raise InputError(f"{archive} is not a file")
    actual = sha256_file(archive)
    if actual != expected:
        raise InputError(f"{archive}: sha256 {actual} differs from the expected {expected}; nothing unpacked")
    root = dest.resolve()
    with zipfile.ZipFile(archive) as z:
        members = z.infolist()
        for m in members:
            target = (root / m.filename).resolve()
            if target != root and root not in target.parents:
                raise InputError(f"{archive}: member {m.filename!r} would unpack outside {dest}")
            if not m.is_dir() and (target.exists() or target.is_symlink()):
                raise InputError(f"{target} already exists; nothing is overwritten")
        dest.mkdir(parents=True, exist_ok=True)
        z.extractall(dest)
    return len(members)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Check an archive's SHA-256, then unpack it.")
    p.add_argument("--zip", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--dest", type=Path, required=True)
    try:
        args = p.parse_args(argv)
    except SystemExit as exc:
        return 2 if exc.code else 0
    try:
        n = unpack(args.zip, args.sha256, args.dest)
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"sha256 OK; unpacked {n} entries from {args.zip} into {args.dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
