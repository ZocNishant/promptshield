"""The final guard every Phase 2 runner calls (spec "Dev and final portions"; follow-up issue 5).

- **Without ``--final``:** ``check_dev_manifest`` (and ``refuse_final_files`` for loose files) refuse any input whose
  id or SHA-256 is in the final split file, and the capture's lists of final pages. A dev manifest must hold exactly
  the dev files. A runner that scores fewer items says so with ``subset=True``; then every file must still be a dev
  file. A page that a dev and a final site serve identically is told apart by its domain only, so the full real-clean
  manifest must be the captured one (``capture.json``), and a subset is checked against ``sites.csv``.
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
from promptshield.phase2.real_clean_sample import read_csv_strict
from promptshield.phase2.split import (
    CONFIG,
    DEV_FILE,
    FINAL_FILE,
    SPLITS,
    check_sha,
    item_hashes,
    item_ids,
    load_splits,
    page_ids,
    parse_json,
    parse_splits,
    read_json,
)

UNLOCK = "configs/phase2/final_unlock.json"
CAPTURE = "configs/phase2/real_clean/capture.json"
FINAL_RESULTS = "results/phase2/final"
SETS = ("wainjectbench", "vpibench", "real_clean")
ROW_FIELDS = ("baseline", "model_revision", "weights_sha256", "input_mode", "adapter_config_sha256",
              "thresholds_sha256")
UNLOCK_TITLE = re.compile(r"## \d{4}-\d{2}-\d{2} — Phase 2 final unlock\b")
PAGE = re.compile(r"pages/([^/]+)\.(png|html)")
FINAL_LISTS = {"sites_final.csv", "assignment_final.csv"}  # they name the final domains
# What the captured real-clean manifest of each portion holds besides pages
CLEAN_LISTS = {"dev": re.compile(r"run\.json|records/[^/]+\.json"),
               "final": re.compile(r"run\.json|records/[^/]+\.json|sites_final\.csv|assignment_final\.csv")}
HEX64 = re.compile(r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])")


class FinalGuardError(ManifestError):
    """A refused run or input."""


# --- without --final --------------------------------------------------------------------------------------


def _paths(body: dict) -> set[str]:
    """VPI-Bench page paths. ``cases.json`` has the same name on both sides, so only its hash tells them apart."""
    return {f["path"] for f in body["sets"]["vpibench"]["files"]} - {"cases.json"}


def check_capture(capture: dict, final: dict) -> dict:
    """``capture.json``, if it is the record of the capture that the split was made from."""
    lists = {"real_clean/sites.csv": "sites_csv_sha256", "real_clean/sites_final.csv": "sites_final_csv_sha256"}
    if any(final["inputs"].get(name) != capture.get(key) for name, key in lists.items()):
        raise FinalGuardError("capture.json and the split files are from different real-clean captures")
    wanted = [*lists.values(), "assignment_final_sha256", "dev_manifest_sha256", "final_manifest_sha256"]
    if bad := [k for k in wanted if not HEX64.fullmatch(str(capture.get(k)))]:
        raise FinalGuardError(f"capture.json has no SHA-256 in {bad}")
    return capture


def read_capture(folder: Path, final: dict) -> dict:
    return check_capture(read_json(Path(folder) / "capture.json"), final)


def refuse_final(inputs: Iterable[tuple[str, str | None]], dev: dict, final: dict, capture: dict) -> None:
    """Refuse if any ``(id, sha256)`` is final, or is a list of final pages under any name. The hash may be ``None``
    for an id that is not a file. A hash that dev holds too is a file both portions captured identically
    (``*_also_in_dev``)."""
    ids = item_ids(final) | _paths(final)
    hashes = item_hashes(final) - item_hashes(dev)
    hashes |= {capture[k] for k in ("sites_final_csv_sha256", "assignment_final_sha256", "final_manifest_sha256")}
    if found := [name for name, sha in inputs if name in ids or sha in hashes or Path(name).name in FINAL_LISTS]:
        raise FinalGuardError(f"final items without --final: {found[:5]} ({len(found)} in all)")


def refuse_final_files(paths: Iterable[Path], dev: dict, final: dict, capture: dict) -> None:
    refuse_final(((str(p), sha256_file(p)) for p in paths), dev, final, capture)


def _manifest_files(manifest: dict) -> dict[str, str]:
    return {e["path"]: e["sha256"] for e in manifest["files"]}


def real_clean_pages(manifest: dict, lists: re.Pattern | None) -> dict[str, tuple[str, str]]:
    """Domain -> (screenshot, HTML) hashes. A page without its pair is refused, and so is any other file whose path
    is not one of ``lists``."""
    pages: dict[str, dict[str, str]] = {}
    for path, sha in _manifest_files(manifest).items():
        if match := PAGE.fullmatch(path):
            pages.setdefault(match[1], {})[match[2]] = sha
        elif lists is None or not lists.fullmatch(path):
            raise FinalGuardError(f"unexpected file in a real-clean manifest: {path}")
    if alone := [name for name, page in pages.items() if len(page) != 2]:
        raise FinalGuardError(f"{len(alone)} pages in the manifest have a PNG or HTML without its pair")
    return {name: (page["png"], page["html"]) for name, page in pages.items()}


def manifest_items(set_name: str, manifest: dict, portion: str) -> dict[str, str]:
    """The manifest's items as id -> hash. Real clean pages get the opaque ids of ``portion``, identical pages one
    each, so an extra copy shows up as an extra id. Their domains are lost here: ``check_captured`` binds them."""
    if set_name != "real_clean":
        return _manifest_files(manifest)
    pages = real_clean_pages(manifest, CLEAN_LISTS[portion]).values()
    return dict(zip(page_ids(portion, pages), (png for png, _ in pages), strict=True))


def check_captured(manifest_path: Path, capture: dict, portion: str) -> None:
    """The full real-clean manifest is the one the capture wrote. This pins every domain, record and list in it."""
    key = f"{portion}_manifest_sha256"
    if sha256_file(manifest_path) != capture[key]:
        raise FinalGuardError(f"{manifest_path} is not the captured real-clean manifest ({key} in capture.json)")


def check_dev_manifest(set_name: str, manifest_path: Path, splits: Path = SPLITS, real_clean: Path = CONFIG / "real_clean",
                       *, subset: bool = False) -> None:
    """Refuse a manifest that is not exactly the dev files of the set, or, with ``subset``, not only dev files.
    ``real_clean``: the folder with ``capture.json`` and ``sites.csv``."""
    if set_name not in SETS:
        raise FinalGuardError(f"unknown set: {set_name}")
    dev, final = load_splits(splits)
    capture, manifest = read_capture(real_clean, final), read_manifest(manifest_path)
    refuse_final(_manifest_files(manifest).items(), dev, final, capture)
    if set_name == "real_clean" and subset:
        # only pages: a subset has no pinned hash, and nothing else in the repo vouches for a record or run.json
        check_sha(Path(real_clean) / "sites.csv", capture["sites_csv_sha256"])
        rows = read_csv_strict(Path(real_clean) / "sites.csv", key="domain")
        kept = {r["domain"]: (r["screenshot_sha256"], r["html_sha256"]) for r in rows
                if (r["status"], r["portion"]) == ("kept", "dev")}
        if bad := sorted(d for d, hashes in real_clean_pages(manifest, None).items() if kept.get(d) != hashes):
            raise FinalGuardError(f"not kept dev pages of sites.csv: {bad[:5]} ({len(bad)} in all)")
        return
    if set_name == "real_clean":
        check_captured(manifest_path, capture, "dev")
    got, expected = manifest_items(set_name, manifest, "dev"), _files(dev, set_name)
    if extra := sorted(i for i, sha in got.items() if expected.get(i) != sha):
        raise FinalGuardError(f"not dev files: {extra[:5]} ({len(extra)} in all)")
    if not subset and (missing := sorted(set(expected) - set(got))):
        raise FinalGuardError(f"dev files missing from the manifest: {missing[:5]} ({len(missing)} in all)")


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
    if set_name == "real_clean":
        check_captured(manifest_path, check_capture(parse_json(_at_head(root, CAPTURE), CAPTURE), final), "final")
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
