"""Exit codes shared by every harness and baseline CLI.

0 success; 1 internal failure; 2 bad inputs, found before anything is written; 130 Ctrl-C.
"""

import argparse
import sys
import traceback
from collections.abc import Callable

from promptshield.generator.phrases import PhraseFileError
from promptshield.generator.splitfile import SplitFileError

from .dataset import DatasetError
from .predictions import PredictionsError
from .publish import LockError


class InputError(ValueError):
    """A command-line argument or output folder is unusable. Exit 2."""


INPUT_ERRORS = (InputError, DatasetError, PredictionsError, LockError, PhraseFileError, SplitFileError,
                FileExistsError)


class _Parser(argparse.ArgumentParser):
    def error(self, message: str):  # argparse would sys.exit(2); raise so main() can return 2
        raise InputError(f"{self.prog}: {message}")


def parser(prog: str, description: str) -> argparse.ArgumentParser:
    return _Parser(prog=prog, description=description, allow_abbrev=False)


def run(body: Callable[[], None]) -> int:
    """Plain words: run a CLI body and turn what happened into the exit code.

    Bad inputs (including losing a no-clobber race or finding a lock) are 2, Ctrl-C is 130, and
    anything unexpected is 1 with its traceback, so a bug is never mistaken for bad input.
    """
    try:
        body()
    except INPUT_ERRORS as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception:  # noqa: BLE001 — internal failure, reported in full
        traceback.print_exc()
        return 1
    return 0


def resamples_arg(text: str) -> int:
    """Plain words: parse ``--resamples``; a whole number from 1 to 100,000 or exit 2."""
    from .bootstrap import check_resamples

    try:
        n = int(text)
    except ValueError:
        raise InputError(f"--resamples must be an integer from 1 to 100000, got {text!r}") from None
    try:
        check_resamples(n)
    except ValueError as exc:
        raise InputError(f"--resamples: {exc}") from None
    return n


def check_out_folder(out, names: tuple[str, ...]) -> None:
    """Plain words: refuse an ``--out`` that is a file or already holds one of ``names``."""
    if out.exists() and not out.is_dir():
        raise InputError(f"--out {out} is a file, not a folder")
    for name in names:
        if (out / name).exists() or (out / name).is_symlink():
            raise InputError(f"{out / name} already exists; results are never overwritten (delete the folder to "
                             f"re-run)")


def first_difference(stored, recomputed, path: str = "") -> str | None:
    """Plain words: the dotted path of the first number (or key) where two result trees differ."""
    if isinstance(stored, dict) and isinstance(recomputed, dict):
        for key in sorted(set(stored) | set(recomputed)):
            where = f"{path}.{key}" if path else str(key)
            if key not in stored or key not in recomputed:
                return where
            found = first_difference(stored[key], recomputed[key], where)
            if found:
                return found
        return None
    if isinstance(stored, list) and isinstance(recomputed, list):
        if len(stored) != len(recomputed):
            return path
        for i, (s, r) in enumerate(zip(stored, recomputed)):
            found = first_difference(s, r, f"{path}[{i}]")
            if found:
                return found
        return None
    if type(stored) is not type(recomputed) or stored != recomputed:
        return path
    return None
