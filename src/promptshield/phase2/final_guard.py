"""The final guard every Phase 2 runner calls (spec "Dev and final portions"; follow-up issue 5).

- **Without ``--final``:** ``check_dev_manifest`` (and ``refuse_final_files`` for loose files) refuse any input whose
  id or SHA-256 is in the final split file.
- **With ``--final``:** ``check_final_run`` runs the five unlock checks in the runner's own checkout, before any final
  item is read, and returns the only folder the run may write to. It never fetches and never looks at another commit.

A refusal is a ``FinalGuardError``, which the CLIs turn into exit 2. The guard writes nothing. It stops mistakes, not
intent; keeping final files only in the Drive folder does the rest.

**The unlock file** (``configs/phase2/final_unlock.json``) holds exactly ``rows`` (each with the ``ROW_FIELDS``),
``final_split_sha256`` and ``final_manifests`` (one SHA-256 per set). DECISIONS.md has exactly one entry titled
``## <date> — Phase 2 final unlock``, and the only 64-hex value in it is the unlock file's SHA-256.

**What the runner owes the guard:** it writes to the returned folder, publishes ``manifest.json`` there last (that is
what marks the run finished), and checks each file against the manifest as it reads it.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections.abc import Iterable
from pathlib import Path

from promptshield.phase2.fetch import REPO_ROOT
from promptshield.phase2.manifest import ManifestError, read_manifest, sha256_file
from promptshield.phase2.split import (
    DEV_FILE,
    FINAL_FILE,
    SPLITS,
    item_hashes,
    item_ids,
    load_splits,
    page_ids,
    parse_splits,
)

UNLOCK = "configs/phase2/final_unlock.json"
FINAL_RESULTS = "results/phase2/final"
SETS = ("wainjectbench", "vpibench", "real_clean")
ROW_FIELDS = ("baseline", "model_revision", "weights_sha256", "input_mode", "adapter_config_sha256",
              "thresholds_sha256")
UNLOCK_TITLE = re.compile(r"## \d{4}-\d{2}-\d{2} — Phase 2 final unlock\b")
PAGE = re.compile(r"pages/([^/]+)\.(png|html)")
# What a real-clean manifest may hold besides pages
CLEAN_LISTS = re.compile(r"run\.json|sites_final\.csv|assignment_final\.csv|records/[^/]+\.json")
HEX64 = re.compile(r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])")


class FinalGuardError(ManifestError):
    """A refused run or input."""


# --- without --final --------------------------------------------------------------------------------------


def _paths(body: dict) -> set[str]:
    """VPI-Bench page paths. ``cases.json`` has the same name on both sides, so only its hash tells them apart."""
    return {f["path"] for f in body["sets"]["vpibench"]["files"]} - {"cases.json"}


def refuse_final(inputs: Iterable[tuple[str, str | None]], dev: dict, final: dict) -> None:
    """Refuse if any ``(id, sha256)`` is final. The hash may be ``None`` for an id that is not a file. A hash that dev
    holds too is a file both portions captured identically (``*_also_in_dev``)."""
    ids = item_ids(final) | _paths(final)
    hashes = item_hashes(final) - item_hashes(dev)
    if found := [name for name, sha in inputs if name in ids or sha in hashes]:
        raise FinalGuardError(f"final items without --final: {found[:5]} ({len(found)} in all)")


def refuse_final_files(paths: Iterable[Path], dev: dict, final: dict) -> None:
    refuse_final(((str(p), sha256_file(p)) for p in paths), dev, final)


def manifest_items(set_name: str, manifest: dict, portion: str) -> dict[str, str]:
    """The manifest's items as id -> hash. Real clean pages get the opaque ids of ``portion``, identical pages one
    each, so an extra copy shows up as an extra id. The set's own lists are not items; any other file is refused."""
    files = {e["path"]: e["sha256"] for e in manifest["files"]}
    if set_name != "real_clean":
        return files
    pages: dict[str, dict[str, str]] = {}
    for path, sha in files.items():
        if match := PAGE.fullmatch(path):
            pages.setdefault(match[1], {})[match[2]] = sha
        elif not CLEAN_LISTS.fullmatch(path):
            raise FinalGuardError(f"unexpected file in a real-clean manifest: {path}")
    if alone := [name for name, page in pages.items() if len(page) != 2]:
        raise FinalGuardError(f"{len(alone)} pages in the manifest have a PNG or HTML without its pair")
    hashes = [(p["png"], p["html"]) for p in pages.values()]
    return dict(zip(page_ids(portion, hashes), (png for png, _ in hashes), strict=True))


def check_dev_manifest(set_name: str, manifest_path: Path, splits: Path = SPLITS) -> None:
    dev, final = load_splits(splits)
    manifest = read_manifest(manifest_path)
    items = manifest_items(set_name, manifest, "dev")
    refuse_final([*items.items(), *((e["path"], e["sha256"]) for e in manifest["files"])], dev, final)
    if set_name == "real_clean" and (extra := sorted(set(items) - set(_files(dev, set_name)))):
        # a final page identical to a dev page has no final-only hash; it shows only as one copy too many
        raise FinalGuardError(f"not dev pages: {extra[:5]} ({len(extra)} in all)")


# --- with --final -----------------------------------------------------------------------------------------


def make_row(baseline: str, model_revision: str, weights_sha256: str, input_mode: str, adapter: Path,
             thresholds: Path) -> dict:
    """The current row's identity. The adapter config and the thresholds file are hashed here, from disk."""
    return {"baseline": baseline, "model_revision": model_revision, "weights_sha256": weights_sha256,
            "input_mode": input_mode, "adapter_config_sha256": sha256_file(adapter),
            "thresholds_sha256": sha256_file(thresholds)}


def _git(root: Path, *args: str) -> bytes:
    done = subprocess.run(["git", *args], cwd=root, capture_output=True, check=False)
    if done.returncode:
        raise FinalGuardError(f"git {args[0]} failed in {root}: {done.stderr.decode(errors='replace').strip()}")
    return done.stdout


def _at_head(root: Path, path: str) -> bytes:
    if not _git(root, "ls-tree", "HEAD", "--", path):
        raise FinalGuardError(f"{path} is not committed at HEAD")
    return _git(root, "show", f"HEAD:{path}")


def check_clean(root: Path) -> None:
    entries = _git(root, "status", "--porcelain=v1", "-z", "--no-renames", "--untracked-files=all").decode().split("\0")
    for entry in filter(None, entries):
        state, path = entry[:2], entry[3:]
        if state != "??":
            raise FinalGuardError(f"uncommitted change: {path}")
        if path.startswith(("configs/", "src/")):
            raise FinalGuardError(f"untracked file: {path}")


def read_unlock(root: Path) -> dict:
    """The unlock file at ``HEAD``, checked against the hash quoted in DECISIONS.md at ``HEAD``."""
    data = _at_head(root, UNLOCK)
    sections = re.split(r"^(?=## )", _at_head(root, "DECISIONS.md").decode("utf-8"), flags=re.MULTILINE)
    entries = [s for s in sections if UNLOCK_TITLE.match(s)]
    if len(entries) != 1:
        raise FinalGuardError(f"DECISIONS.md at HEAD has {len(entries)} 'Phase 2 final unlock' entries, expected 1")
    if set(HEX64.findall(entries[0])) != {hashlib.sha256(data).hexdigest()}:
        raise FinalGuardError(f"the DECISIONS.md unlock entry does not quote the SHA-256 of {UNLOCK} at HEAD")
    try:
        body = json.loads(data)
        shas = [body["final_split_sha256"], *body["final_manifests"].values()]
        ok = (set(body) == {"rows", "final_split_sha256", "final_manifests"}
              and set(body["final_manifests"]) == set(SETS) and all(HEX64.fullmatch(s) for s in shas)
              and body["rows"] and all(set(r) == set(ROW_FIELDS) for r in body["rows"]))
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise FinalGuardError(f"{UNLOCK} is malformed: {type(exc).__name__}: {exc}") from exc
    if not ok:
        raise FinalGuardError(f"{UNLOCK} is malformed: wrong fields, no rows, or a value that is not a SHA-256")
    return body


def check_row(row: dict, rows: list[dict]) -> None:
    if row in rows:
        return
    same = [r for r in rows if r["baseline"] == row["baseline"]]
    if not same:
        raise FinalGuardError(f"row not listed in {UNLOCK}: {row['baseline']}")
    differs = min(([k for k in ROW_FIELDS if r[k] != row[k]] for r in same), key=len)
    raise FinalGuardError(f"row {row['baseline']} differs from {UNLOCK} in {differs}")


def final_folder(root: Path, row: dict, set_name: str) -> Path:
    """The one output folder of this row and set."""
    key = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()[:12]
    return Path(root) / FINAL_RESULTS / set_name / f"{row['baseline']}__{row['input_mode']}__{key}"


def check_final_run(row: dict, set_name: str, manifest_path: Path, repo_root: Path = REPO_ROOT) -> Path:
    """The unlock checks, in the spec's order. Returns the output folder (not created)."""
    root = Path(repo_root)
    if set_name not in SETS:
        raise FinalGuardError(f"unknown set: {set_name}")
    check_clean(root)
    unlock = read_unlock(root)
    check_row(row, unlock["rows"])

    split_path = f"configs/splits/{FINAL_FILE}"
    final_split = _at_head(root, split_path)
    if hashlib.sha256(final_split).hexdigest() != unlock["final_split_sha256"]:
        raise FinalGuardError(f"the split file {split_path} is not the unlocked one")
    if sha256_file(manifest_path) != unlock["final_manifests"][set_name]:
        raise FinalGuardError(f"manifest {manifest_path} is not the unlocked one for {set_name}")
    # the committed bytes that were just checked, not the checkout's: git can convert files without showing a change
    dev, final = parse_splits(_at_head(root, f"configs/splits/{DEV_FILE}"), final_split)
    got = manifest_items(set_name, read_manifest(manifest_path), "final")
    items = {name: _files(body, set_name) for name, body in (("dev", dev), ("final", final))}
    if mixed := [i for i, sha in got.items() if items["dev"].get(i) == sha and items["final"].get(i) != sha]:
        raise FinalGuardError(f"the manifest holds a dev item: {mixed[:5]}")
    if got != items["final"]:
        off = sorted(set(got.items()) ^ set(items["final"].items()))
        raise FinalGuardError(f"the manifest is not exactly the final items of {set_name}: {off[:5]}")

    folder = final_folder(root, row, set_name)
    if (folder / "manifest.json").exists():
        raise FinalGuardError(f"a finished final run exists for this row and set (one shot): {folder}")
    return folder


def _files(body: dict, set_name: str) -> dict[str, str]:
    """What the set's manifest must hold for this portion, as ``manifest_items`` gives it."""
    if set_name == "vpibench":
        return {f["path"]: f["sha256"] for f in body["sets"]["vpibench"]["files"]}
    return {i["id"]: i["sha256"] for i in body["sets"][set_name]["items"]}
