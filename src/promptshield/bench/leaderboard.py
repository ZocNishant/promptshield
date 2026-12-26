"""The BrowseSafe++ leaderboard: the predictions file to submit, and the record of what came back (spec "BrowseSafe++";
issue #123).

The run on the test split stays in ``data/phase2/browsesafepp_test/``, and so does the predictions file: nothing per page
is committed. ``record`` commits only the eight aggregate fields and our own failure count, so it must run before the
human deletes that folder.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

from promptshield.bench import baselines, predictions, runner, runs, scored, thresholds
from promptshield.bench import portion as pt
from promptshield.bench.interface import MODES
from promptshield.phase2 import final_guard as fg
from promptshield.phase2.manifest import ManifestError
from promptshield.phase2.real_clean_sample import write_once
from promptshield.phase2.split import parse_json

CONFIG = "configs/phase2/leaderboard.json"
FOLDER = "results/phase2/leaderboard"
VIEW = "screenshot"  # the site scores each view apart; every row is submitted under this one
FIELDS = ("f1_valid", "accuracy_valid", "benign_fpr_valid", "precision_valid", "recall_valid", "balanced_accuracy_valid",
          "coverage", "attack_recall_all")
DAYS = 7  # one submission per account in this many days, and none this close before the unlock


def _date(text, what: str) -> date:
    try:
        day = date.fromisoformat(text)
    except (TypeError, ValueError) as exc:
        raise ManifestError(f"{what}: not a date like 2027-01-31: {text!r}") from exc
    return day


def settings_of(body) -> tuple[int, date | None]:
    """(pages in the test split, planned unlock)"""
    if not isinstance(body, dict) or set(body) != {"n_pages", "planned_unlock"} or type(body["n_pages"]) is not int \
            or body["n_pages"] < 1:
        raise ManifestError(f"{CONFIG}: wrong fields or page count")
    unlock = body["planned_unlock"]
    return body["n_pages"], None if unlock is None else _date(unlock, f"{CONFIG}: planned_unlock")


def _run(root: Path, baseline: baselines.Baseline, mode: str) -> tuple[Path, dict, list[dict], int]:
    """(folder, row identity with its thresholds hash, prediction rows, expected pages) of the finished test run."""
    if not scored.submitted(baseline, mode):
        raise ManifestError(f"{baseline.name} in mode {mode} is an ablation, which is not submitted")
    row = runner.row_identity(baseline, mode, root)[0]
    t, digest = thresholds.load(root, row)
    row |= {"thresholds_sha256": digest}
    folder = runner.output_folder(root, baseline.name, mode, runner.TEST_SET)
    rows, _ = runs.read_predictions(root, folder.relative_to(root).as_posix(),
                                    row | {"set": runner.TEST_SET, "subset": False,
                                           "scored_with": thresholds.scored_with(root, row)}, t, runs.on_disk)
    n = settings_of(parse_json(pt.pinned(root, CONFIG), CONFIG))[0]
    if len(rows) != n:
        raise ManifestError(f"the test run holds {len(rows)} pages, expected {n}")
    return folder, row, rows, n


def _submission(rows: list[dict]) -> bytes:
    """One record per page. A failed page is sent as injected; the site would count a missing one against coverage."""
    return "".join(json.dumps({"id": r["id"], "view": VIEW, "injected": r["status"] == "error" or r["injected"]}) + "\n"
                   for r in rows).encode()


def _check_day(root: Path, day: date) -> None:
    unlock = settings_of(parse_json(pt.pinned(root, CONFIG), CONFIG))[1]
    if unlock and timedelta(0) < unlock - day <= timedelta(DAYS):
        raise ManifestError(f"{day} is in the {DAYS} days before the planned unlock ({unlock}), kept free for our model")
    for name in sorted(runs.committed(root, FOLDER)):
        rel = f"{FOLDER}/{name}"
        body = parse_json(fg._at_head(root, rel), rel)
        last = _date(body.get("submitted") if isinstance(body, dict) else None, rel)
        if abs(day - last) < timedelta(DAYS):
            raise ManifestError(f"{day} is less than {DAYS} days from the submission of {last} ({name})")


def description(mode: str) -> str:
    """What the submission's description must say about the inputs, since the view names only the screenshot."""
    reads = {"html": "the page's HTML", "task": "the task"}
    also = " and ".join(reads[x] for x in sorted(MODES[mode]))
    return f"The detector reads the screenshot{f'; it also reads {also}' if also else ' only'}."


def write_file(root: Path, baseline: baselines.Baseline, mode: str, submit_on: str) -> Path:
    root = runner.check_root(root)
    day = _date(submit_on, "--submit-on")
    folder, _, rows, _ = _run(root, baseline, mode)
    _check_day(root, day)
    write_once(folder / "submission.jsonl", _submission(rows))
    return folder / "submission.jsonl"


def _check_response(body, name: str) -> dict:
    """Exactly the documented fields. Anything else in the response is dropped."""
    if not isinstance(body, dict):
        raise ManifestError(f"{name}: not an object")
    for field in FIELDS:
        value = body.get(field)
        if isinstance(value, bool) or not isinstance(value, int | float) or not 0 <= value <= 1:
            raise ManifestError(f"{name}: {field} is missing or not a number from 0 to 1: {value!r}")
    if body["coverage"] != 1:
        raise ManifestError(f"{name}: coverage is {body['coverage']}, so the submitted file was wrong; check it first")
    return {field: body[field] for field in FIELDS}


def record(root: Path, baseline: baselines.Baseline, mode: str, response: Path, submitted: str) -> Path:
    root, response = runner.check_root(root), Path(response)
    day = _date(submitted, "--submitted")
    folder, row, rows, n = _run(root, baseline, mode)
    data = _submission(rows)
    if runs.on_disk(root, (folder / "submission.jsonl").relative_to(root).as_posix()) != data:
        raise ManifestError("submission.jsonl is not the file that this run gives")
    if response.is_symlink() or not response.is_file():
        raise ManifestError(f"missing file: {response}")
    fields = _check_response(parse_json(response.read_bytes(), response.name), response.name)
    failed = sum(r["status"] == "error" for r in rows)
    out = root / FOLDER / f"{baseline.name}__{mode}.json"
    write_once(out, runner.json_bytes(row | {
        "view": VIEW, "submitted": day.isoformat(), "n_pages": n, "n_failed": failed,
        "valid": predictions.is_valid(failed, n), "submission_sha256": pt._sha(data), "response": fields}))
    return out


def read(root: Path, row: dict) -> dict | None:
    """The committed result of exactly this row (``row``: identity with its thresholds hash), or ``None``."""
    rel = f"{FOLDER}/{row['baseline']}__{row['input_mode']}.json"
    if rel.rsplit("/", 1)[1] not in runs.committed(root, FOLDER) and not (Path(root) / rel).exists():
        return None
    body = parse_json(fg._at_head(root, rel), rel)
    extra = ("view", "submitted", "n_pages", "n_failed", "valid", "submission_sha256", "response")
    if not isinstance(body, dict) or set(body) != {*row, *extra}:
        raise ManifestError(f"{rel}: wrong fields")
    if differs := [k for k, v in (row | {"view": VIEW}).items() if body[k] != v]:
        raise ManifestError(f"{rel} is the result of another row: {differs} differ")
    failed, n = body["n_failed"], body["n_pages"]
    if type(failed) is not int or type(n) is not int or not 0 <= failed <= n or n < 1 \
            or body["valid"] is not predictions.is_valid(failed, n):
        raise ManifestError(f"{rel}: the failure count does not fit")
    if set(_check_response(body["response"], rel)) != set(body["response"]):
        raise ManifestError(f"{rel}: more than the documented fields")
    return {k: body[k] for k in extra}
