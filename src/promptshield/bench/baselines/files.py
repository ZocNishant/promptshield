"""The files behind a row. Its adapter config lists each one with its SHA-256, and ``load`` checks them all before it uses
any."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path

from promptshield.phase2.manifest import ManifestError, sha256_file


def combined_sha256(files: Mapping[str, str]) -> str:
    """The one hash of a row's identity: the file's own, or, for several, that of the lines ``<sha256>  <name>`` sorted by
    name."""
    if len(files) == 1:
        return next(iter(files.values()))
    return hashlib.sha256("".join(f"{files[n]}  {n}\n" for n in sorted(files)).encode()).hexdigest()


def check(paths: Mapping[str, Path], expected: Mapping[str, str]) -> None:
    """``ManifestError``, naming the file, unless every expected file is there with its hash."""
    for name, sha256 in expected.items():
        if name not in paths or not Path(paths[name]).is_file():
            raise ManifestError(f"missing file: {name}")
        if (found := sha256_file(paths[name])) != sha256:
            raise ManifestError(f"{name} has SHA-256 {found}, not {sha256}")


def expect(config: Mapping, implemented: Mapping) -> None:
    """``ManifestError`` unless the config states these settings, which are fixed in the code."""
    if differs := [k for k, v in implemented.items() if config.get(k) != v]:
        raise ManifestError(f"the adapter config asks for settings that the code does not implement: {differs}")


def download(repo: str, revision: str, names: list[str]) -> dict[str, Path]:
    """Name -> path in the Hub's cache, at a pinned revision. All in one folder, so a loader can be given the folder."""
    from huggingface_hub import hf_hub_download

    try:
        return {n: Path(hf_hub_download(repo, n, revision=revision)) for n in names}
    except OSError as exc:  # no network, no access to a gated model, no such file
        raise ManifestError(f"cannot get {repo}@{revision} from the Hub: {type(exc).__name__}. A gated model needs its "
                            "licence accepted and HF_TOKEN set") from exc
