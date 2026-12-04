"""Check an archive's SHA-256, then unpack it: for Colab, before anything reads the data.

    python scripts/colab_unpack.py --zip /content/drive/MyDrive/promptshield/v1.zip \\
        --sha256 b8223315c61272d231ead79ddb26aec0f444d0a5cc092cd36dfcb3c61a115d9a --dest data/generated

The whole archive is hashed before a single file is written, and extracted from the same open file
that was hashed. Every member must unpack inside ``--dest``, no two members may unpack to the same
path, and no member may already exist there. Files are created exclusively, so nothing is ever
overwritten, even a file that appears after the checks.

Exit codes: 0 unpacked; 1 internal failure; 2 bad inputs (hash mismatch, malformed --sha256, a
member outside --dest, two members on one path, a file already present, missing archive).
"""

import argparse
import hashlib
import re
import shutil
import sys
import zipfile
from pathlib import Path
from typing import BinaryIO


class InputError(ValueError):
    pass


def sha256_stream(f: BinaryIO) -> str:
    h = hashlib.sha256()
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
    return h.hexdigest()


def plan_members(z: zipfile.ZipFile, root: Path) -> list[tuple[zipfile.ZipInfo, Path]]:
    """Plain words: where each member will go, refusing a member that lands outside ``root``, two
    members that land on the same path, and a file whose path already exists."""
    plan, seen = [], {}
    for m in z.infolist():
        target = (root / m.filename).resolve()
        if target != root and root not in target.parents:
            raise InputError(f"member {m.filename!r} would unpack outside {root}")
        if target in seen:
            raise InputError(f"members {seen[target]!r} and {m.filename!r} both unpack to {target}")
        seen[target] = m.filename
        if not m.is_dir() and (target.exists() or (root / m.filename).is_symlink()):
            raise InputError(f"{target} already exists; nothing is overwritten")
        plan.append((m, target))
    return plan


def unpack(archive: Path, expected: str, dest: Path) -> int:
    """Plain words: refuse unless the archive's hash is ``expected``; then extract it into ``dest``
    from the same open file that was hashed, so a swapped archive is never unpacked. Every file is
    created exclusively: one that appears after the checks is left untouched and the run stops."""
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise InputError("--sha256 must be 64 lower-case hex characters")
    if not archive.is_file():
        raise InputError(f"{archive} is not a file")
    root = dest.resolve()
    with open(archive, "rb") as f:
        actual = sha256_stream(f)
        if actual != expected:
            raise InputError(f"{archive}: sha256 {actual} differs from the expected {expected}; nothing unpacked")
        f.seek(0)
        with zipfile.ZipFile(f) as z:
            plan = plan_members(z, root)
            root.mkdir(parents=True, exist_ok=True)
            for m, target in plan:
                if m.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    with z.open(m) as src, open(target, "xb") as out:
                        shutil.copyfileobj(src, out)
                except FileExistsError:
                    raise InputError(f"{target} appeared during unpacking; it is left untouched") from None
    return len(plan)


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
