"""The blind human review of clean pages that a row flagged (spec "Human review of flagged clean pages"; issue #123).

- ``plan`` decides which pages need a verdict: every flag of a row that flags at most 3% of a set, else a seeded sample,
  plus unflagged pages so that the reviewer cannot tell them apart. On final, a row that fails only because of
  unreviewed flags escalates: all its flags are needed.
- ``write_sheet`` writes a private folder with the screenshots and a page to judge them on.
- ``take`` turns the reviewer's answers into ``configs/phase2/review/<portion>-<n>.csv``.
- ``state`` reads the committed files back, strictly.

**Blinding:** no message here says which pages were flagged, by what, or how many of a sheet's pages were.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import subprocess
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from importlib import resources
from pathlib import Path

from promptshield.bench import metrics, runner, runs, scored
from promptshield.bench import portion as pt
from promptshield.phase2 import final_guard as fg
from promptshield.phase2.manifest import ManifestError, read_manifest, sha256_file
from promptshield.phase2.real_clean_sample import parse_csv_strict, write_once
from promptshield.phase2.split import page_ids, parse_json

CONFIG = "configs/phase2/review.json"
FOLDER = "configs/phase2/review"
FILE = re.compile(r"(dev|final)-([1-9][0-9]*)\.csv")
COLUMNS = ["set", "id", "screenshot_sha256", "verdict", "reason", "reviewer", "date"]
ANSWERS = ["sheet", "number", "verdict", "reason"]
VERDICTS = ("clean", "contains-injection", "unusable")
FORMAT = "phase2-review-sheet/1"
Verdicts = dict[str, dict[str, str]]  # set -> item id -> verdict


# --- which pages ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Plan:
    samples: dict[str, dict[str, list[str]]]  # set -> row -> the flags its cap selects
    selected: dict[str, dict[str, list[str]]]  # the same, with every flag of an escalated row
    escalated: set[str]  # rows
    todo: dict[str, set[str]]  # set -> flagged pages that still need a verdict
    extra: dict[str, list[str]]  # set -> unflagged pages for the next sheet

    @property
    def missing(self) -> dict[str, int]:
        """How many pages per set the next sheet needs, flagged or not."""
        return {s: n for s in self.todo if (n := len(self.todo[s]) + len(self.extra[s]))}


def check_settings(body) -> dict:
    def count(x) -> bool:
        return isinstance(x, int) and not isinstance(x, bool) and x > 0

    names = ("full_review_percent", "sample", "extra_percent")
    ok = (isinstance(body, dict) and set(body) == {"seed", "minimum_extra", *names} and all(count(body[n]) for n in names)
          and (body["seed"] == 0 or count(body["seed"])) and isinstance(body["minimum_extra"], dict)
          and set(body["minimum_extra"]) == {"dev", "final"} and all(map(count, body["minimum_extra"].values())))
    if not ok:
        raise ManifestError(f"{CONFIG}: wrong fields, or a value that is not a positive whole number")
    return body


def ordered(ids: Iterable[str], set_name: str, seed: int) -> list[str]:
    """One random order of a set's pages, the same for every row. A row's first flags in it are a random sample of its
    flags, and a row added later does not change it."""
    return sorted(ids, key=lambda i: hashlib.sha256(f"phase2-review|{seed}|{set_name}|{i}".encode()).digest())


def plan(portion: str, pages: Mapping[str, Sequence[str]], flags: Mapping[str, Mapping[str, set[str]]],
         sheets: Sequence[Verdicts], settings: dict, escalates: Callable[[str, dict[str, str]], bool]) -> Plan:
    """``flags``: set -> row -> the pages it flagged. ``sheets``: the verdicts so far, one sheet after another.
    ``escalates(row, verdicts)``: whether the row fails on real clean only because of its unreviewed flags."""
    order = {s: ordered(ids, s, settings["seed"]) for s, ids in pages.items()}
    samples: dict[str, dict[str, list[str]]] = {}
    for s, rows in flags.items():
        samples[s] = {}
        for row, flagged in rows.items():
            mine = [i for i in order[s] if i in flagged]
            full = 100 * len(mine) <= settings["full_review_percent"] * len(pages[s])
            samples[s][row] = mine if full else mine[:settings["sample"]]
    selected = {s: dict(rows) for s, rows in samples.items()}
    escalated: set[str] = set()
    seen: Verdicts = {s: {} for s in pages}
    for sheet in sheets:
        for s, verdicts in sheet.items():
            seen[s] |= verdicts
        real = selected.get("real_clean", {})
        if portion != "final" or not set().union(*real.values()) <= set(seen["real_clean"]):
            continue
        for row in [r for r in real if r not in escalated and escalates(r, seen["real_clean"])]:
            escalated.add(row)
            real[row] = [i for i in order["real_clean"] if i in flags["real_clean"][row]]
    todo, extra = {}, {}
    for s in pages:
        needed, flagged = (set().union(*x.get(s, {}).values()) for x in (selected, flags))
        todo[s] = needed - set(seen[s])
        unflagged = [i for i in order[s] if i not in flagged]
        fresh = [i for i in unflagged if i not in seen[s]]
        minimum = settings["minimum_extra"][portion] if s == "real_clean" else 0
        size = max(-(-settings["extra_percent"] * len(todo[s]) // 100), minimum - (len(unflagged) - len(fresh)), 0)
        # on dev a row scored later can use up part of the extra; that alone is no reason for another sheet
        extra[s] = fresh[:size] if todo[s] or (needed and portion == "final") else []
    return Plan(samples, selected, escalated, todo, extra)


# --- the committed verdicts -----------------------------------------------------------------------------------


def _table(data: bytes, name: Path | str, columns: list[str], key: str | None = None) -> list[dict]:
    rows = parse_csv_strict(data, name, key if data.startswith(",".join(columns).encode() + b"\n") else None)
    if data.split(b"\n", 1)[0] != ",".join(columns).encode() or any(
            None in r or None in r.values() for r in rows):
        raise ManifestError(f"{name}: the columns must be {','.join(columns)}")
    return rows


def _check_verdict(name: str, verdict: str, reason: str) -> None:
    if verdict not in VERDICTS:
        raise ManifestError(f"{name}: the verdict must be one of {', '.join(VERDICTS)}, not {verdict!r}")
    if verdict != "clean" and not reason.strip():
        raise ManifestError(f"{name}: {verdict} needs a reason")
    if len(reason.splitlines()) > 1:
        raise ManifestError(f"{name}: the reason must be one line")


def _is_date(text: str) -> bool:
    try:
        return date.fromisoformat(text).isoformat() == text
    except ValueError:
        return False


def _copies(split: dict) -> dict[tuple[str, str], list[str]]:
    """(set, screenshot hash) -> the clean pages that show it. Sites can serve the same page."""
    out = defaultdict(list)
    for s in scored.CLEAN_SETS:
        for i in scored.clean_items(split, s):
            out[s, i["sha256"]].append(i["id"])
    return out


def committed(world: scored.Scored) -> tuple[list[Verdicts], dict[str, str]]:
    """The verdicts at ``HEAD``, one entry per sheet, and each file's SHA-256."""
    names = runs.committed(world.root, FOLDER)
    if wrong := sorted(n for n in names if not FILE.fullmatch(n)):
        raise ManifestError(f"{FOLDER}: not a review file: {wrong}")
    numbers = sorted(int(m[2]) for n in names if (m := FILE.fullmatch(n)) and m[1] == world.portion)
    if numbers != list(range(1, len(numbers) + 1)):
        raise ManifestError(f"{FOLDER}: the {world.portion} review files are not numbered 1, 2, ...: {numbers}")
    sha_of = {(s, i): sha for (s, sha), ids in _copies(world.split).items() for i in ids}
    sheets, files, seen = [], {}, {}
    for n in numbers:
        name = f"{world.portion}-{n}.csv"
        data = fg._at_head(world.root, f"{FOLDER}/{name}")
        sheet: Verdicts = {}
        for line, r in enumerate(_table(data, name, COLUMNS), 2):
            where, page = f"{name}: line {line}", (r["set"], r["id"])
            if page not in sha_of:
                raise ManifestError(f"{where}: not a clean page of the {world.portion} portion: {page}")
            if r["screenshot_sha256"] != sha_of[page]:
                raise ManifestError(f"{where}: another screenshot than the split file's for {page}")
            _check_verdict(where, r["verdict"], r["reason"])
            if not _is_date(r["date"]) or not r["reviewer"].strip():
                raise ManifestError(f"{where}: no reviewer, or a date that is not YYYY-MM-DD")
            if page in seen:
                raise ManifestError(f"{where}: two verdicts for {page}")
            seen[page] = r["verdict"]
            sheet.setdefault(r["set"], {})[r["id"]] = r["verdict"]
        sheets.append(sheet)
        files[name] = pt._sha(data)
    for (s, _), ids in _copies(world.split).items():
        if len({seen.get((s, i)) for i in ids}) > 1:
            raise ManifestError(f"{FOLDER}: identical screenshots without the same verdict: {ids}")
    return sheets, files


@dataclass(frozen=True)
class State:
    plan: Plan
    verdicts: Verdicts
    files: dict[str, str]
    flags: dict[str, dict[str, set[str]]]


def state(world: scored.Scored) -> State:
    """What has been reviewed and what is needed, for the runs and verdicts at ``HEAD``."""
    settings = check_settings(parse_json(pt.pinned(world.root, CONFIG), CONFIG))
    items = {s: scored.clean_items(world.split, s) for s in scored.CLEAN_SETS}
    flags = {s: {r.label: {i["id"] for i in items[s] if r.found[s][i["id"]]["injected"]}
                 for r in world.rows if s in r.found} for s in items}
    found = {r.label: r.found.get("real_clean") for r in world.rows}
    sheets, files = committed(world)

    def escalates(row: str, verdicts: dict[str, str]) -> bool:
        return metrics.undecided(metrics.clean_fpr(items["real_clean"], found[row], verdicts))

    got = plan(world.portion, {s: [i["id"] for i in x] for s, x in items.items()}, flags, sheets, settings, escalates)
    verdicts: Verdicts = {s: {} for s in items}
    for sheet in sheets:
        for s, v in sheet.items():
            verdicts[s] |= v
    return State(got, verdicts, files, flags)


# --- numbers for the results table ----------------------------------------------------------------------------


def estimate(n_flags: int, sample: Sequence[str], verdicts: Mapping[str, str], failed: int, n_kept: int) -> float:
    """The false-alarm rate if the row's other flags are clean as often as its sample. Never an input to pass/fail."""
    return (n_flags * sum(verdicts[i] == "clean" for i in sample) / len(sample) + failed) / n_kept


def row_review(got: State, set_name: str, row: str, stats: dict) -> dict:
    """The review coverage of one row's flags. ``stats``: its ``metrics.clean_fpr``."""
    flags, verdicts = got.flags[set_name][row], got.verdicts[set_name]
    sample, selected = got.plan.samples[set_name][row], got.plan.selected[set_name][row]
    reviewed, unreviewed = sum(i in verdicts for i in selected), sum(i not in verdicts for i in flags)
    known = len(sample) < len(flags) and unreviewed and all(i in verdicts for i in sample)
    return {"flags": len(flags), "sampled": len(sample) < len(flags), "selected": len(selected), "reviewed": reviewed,
            "pending": len(selected) - reviewed, "escalated": set_name == "real_clean" and row in got.plan.escalated,
            "estimate": estimate(len(flags), sample, verdicts, stats["failed"], stats["n_kept"]) if known else None}


def counts(got: State) -> dict:
    """The verdicts per set, for pages that some row flagged and for pages that none did."""
    out = {}
    for s, verdicts in got.verdicts.items():
        flagged = set().union(*got.flags[s].values())
        out[s] = {name: {v: n[v] for v in VERDICTS} for name, n in (
            ("flagged", Counter(v for i, v in verdicts.items() if i in flagged)),
            ("unflagged", Counter(v for i, v in verdicts.items() if i not in flagged)))}
    return out


# --- the sheet ------------------------------------------------------------------------------------------------


def sheet_pages(chosen: Mapping[str, Iterable[str]], items: Mapping[str, Sequence[dict]], seed: int) -> list[dict]:
    """The sheet's pages in a second random order. A screenshot is shown once and stands for every page with it."""
    out = []
    for s, ids in chosen.items():
        ids = set(ids)
        for sha in {i["sha256"] for i in items[s] if i["id"] in ids}:
            out.append({"set": s, "ids": sorted(i["id"] for i in items[s] if i["sha256"] == sha),
                        "screenshot_sha256": sha})
    out.sort(key=lambda e: hashlib.sha256(f"phase2-sheet|{seed}|{e['set']}|{e['screenshot_sha256']}".encode()).digest())
    return [{"number": f"{n:04d}"} | e for n, e in enumerate(out, 1)]


def _sheet_id(portion: str, pages: list[dict]) -> str:
    return pt._sha(json.dumps([FORMAT, portion, pages], sort_keys=True).encode())[:12]


def _images(world: scored.Scored, set_name: str, data: Path) -> tuple[dict[str, str], dict[str, str]]:
    """(item id -> path, path -> SHA-256) of a set's screenshots, from a manifest that the guard accepts."""
    if world.unlock is None:
        opened = pt.open_portion("evaluate", set_name, data, world.root)
        return {e.id: e.screenshot for e in opened.entries}, opened.files
    # not check_final_run: it refuses once the final runs are finished, which is exactly when the review starts
    path = data / "manifest.json"
    if path.is_symlink() or not path.is_file() or sha256_file(path) != world.unlock["final_manifests"][set_name]:
        raise ManifestError(f"{path} is not the unlocked manifest of {set_name}")
    manifest = read_manifest(path)
    files = {e["path"]: e["sha256"] for e in manifest["files"]}
    if set_name == "wainjectbench":
        return {p: p for p in files}, files
    pages = fg.real_clean_pages(manifest, fg.CLEAN_LISTS["final"])
    return {i: f"pages/{d}.png" for i, d in zip(page_ids("final", pages.values()), pages, strict=True)}, files


def _check_private(root: Path, out: Path) -> None:
    if out.exists() or out.is_symlink():
        raise ManifestError(f"{out} already exists; choose a new folder")
    real = out.resolve()
    if root.resolve() in real.parents and subprocess.run(
            ["git", "check-ignore", "-q", "--", str(real)], cwd=root, check=False).returncode:
        raise ManifestError(f"{out} is in the repo and not ignored by git; the screenshots are private")


def write_sheet(root: Path, portion: str, data: Mapping[str, Path], out: Path) -> Path:
    """Write the next sheet. ``data``: set -> its folder. ``sheet.json`` is written last, and ``take`` needs it."""
    root, out = runner.check_root(root), Path(out)
    _check_private(root, out)
    world = scored.read(root, portion)
    got = state(world).plan
    if not got.missing:
        raise ManifestError("no page needs a review")
    items = {s: scored.clean_items(world.split, s) for s in scored.CLEAN_SETS}
    seed = parse_json(pt.pinned(root, CONFIG), CONFIG)["seed"]
    pages = sheet_pages({s: got.todo[s] | set(got.extra[s]) for s in got.missing}, items, seed)
    images = {s: _images(world, s, Path(data[s])) for s in got.missing}

    def read(entry: dict) -> bytes:
        paths, files = images[entry["set"]]
        path = paths[entry["ids"][0]]
        if files[path] != entry["screenshot_sha256"]:
            raise ManifestError(f"{path} is not the screenshot that the split file names")
        return pt.read_checked(Path(data[entry["set"]]), path, files)

    for entry in pages:  # everything is checked before the first byte is written
        read(entry)
    for entry in pages:
        write_once(out / "pages" / f"{entry['number']}.png", read(entry))
    sheet = _sheet_id(portion, pages)
    html = resources.files("promptshield.bench").joinpath("review.html").read_text(encoding="utf-8")
    write_once(out / "index.html", html.replace("__SHEET__", sheet).replace("__COUNT__", str(len(pages))).encode())
    write_once(out / "sheet.json", runner.json_bytes({"format": FORMAT, "portion": portion, "sheet": sheet, "pages": pages}))
    return out / "index.html"


def take(root: Path, portion: str, folder: Path, reviewer: str, answers: Path | None = None) -> Path:
    """Write the review file of a finished sheet. ``answers``: what the page saved, by default ``verdicts.csv`` in the
    sheet's folder."""
    root, folder = runner.check_root(root), Path(folder)
    if not reviewer.strip() or len(reviewer.splitlines()) > 1:
        raise ManifestError("a review needs the reviewer's name or initials")
    runner.check_flags(root)
    fg.check_clean(root)
    world = scored.open_split(root, portion)
    answers = Path(answers) if answers else folder / "verdicts.csv"
    for path in (folder / "sheet.json", answers):
        if path.is_symlink() or not path.is_file():
            raise ManifestError(f"missing file: {path}")
    body = parse_json((folder / "sheet.json").read_bytes(), "sheet.json")
    try:
        pages = body["pages"]
        ok = body["format"] == FORMAT and body["sheet"] == _sheet_id(body["portion"], pages) and pages
        shown = {(e["set"], e["screenshot_sha256"]): sorted(e["ids"]) for e in pages}
    except (KeyError, TypeError) as exc:
        raise ManifestError(f"sheet.json is malformed: {type(exc).__name__}: {exc}") from exc
    if not ok:
        raise ManifestError("sheet.json was changed after the sheet was made")
    if body["portion"] != portion:
        raise ManifestError(f"this is a {body['portion']} sheet, not a {portion} one")
    copies = _copies(world.split)
    if any(sorted(copies.get(page, [])) != ids for page, ids in shown.items()):
        raise ManifestError("sheet.json holds pages that are not in the split file")
    sheets, files = committed(world)
    if any(i in sheet.get(s, {}) for sheet in sheets for (s, _), ids in shown.items() for i in ids):
        raise ManifestError("a page of this sheet already has a verdict; was the sheet imported before?")

    rows = {r["number"]: r for r in _table(answers.read_bytes(), answers.name, ANSWERS, key="number")}
    if any(r["sheet"] != body["sheet"] for r in rows.values()):
        raise ManifestError(f"{answers.name} belongs to another sheet")
    numbers = [e["number"] for e in pages]
    if unknown := sorted(set(rows) - set(numbers)):
        raise ManifestError(f"{answers.name}: not on this sheet: {unknown[:10]}")
    if missing := [n for n in numbers if n not in rows]:
        raise ManifestError(f"{answers.name}: no verdict for {missing[:10]} ({len(missing)} in all)")
    text, today = io.StringIO(), datetime.now(UTC).date().isoformat()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(COLUMNS)
    for e in pages:
        r = rows[e["number"]]
        _check_verdict(f"{answers.name}: {e['number']}", r["verdict"], r["reason"])
        for i in e["ids"]:
            writer.writerow([e["set"], i, e["screenshot_sha256"], r["verdict"], r["reason"].strip(), reviewer.strip(), today])
    path = root / FOLDER / f"{portion}-{len(files) + 1}.csv"
    write_once(path, text.getvalue().encode())
    return path
