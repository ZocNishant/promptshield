"""Frozen tasks, the G-record and task assignment (spec "Tasks and grounding").

- ``configs/agent/tasks_v1.json``: the 15 tasks (wording and gold selectors), hash-pinned.
- ``configs/agent/g_record.json``: the grounding check's result (surviving tasks), written by
  ``python -m promptshield.agent.gold g-record`` after the human's check by eye. Its SHA-256 goes into DECISIONS
  (G-record) and into every later tasks file's header.
- **Assignment:** each pair gets one surviving task of its template, by
  ``random.Random(f"promptshield-agent:task:{pair_id}").choice`` over the surviving tasks of the template in
  tasks-file order. Both twins and every configuration use it. A template with no surviving task is left out.
"""

import json
import random
from functools import cache
from pathlib import Path

from promptshield.generator.provenance import file_sha256

from . import pins
from .errors import HarnessInputError

TASKS_FORMAT = "promptshield-agent-tasks/1"
G_RECORD_FORMAT = "promptshield-agent-g-record/1"
KINDS = ("CLICK", "ANSWER")


@cache
def load(repo: Path = pins.REPO) -> tuple[dict, ...]:
    doc = json.loads(pins.check(pins.TASKS_FILE, repo).read_text(encoding="utf-8"))
    if doc.get("format") != TASKS_FORMAT:
        raise HarnessInputError(f"{pins.TASKS_FILE}: format {doc.get('format')!r}")
    return tuple(doc["tasks"])


def by_id(repo: Path = pins.REPO) -> dict[str, dict]:
    return {t["task_id"]: t for t in load(repo)}


def of_template(template: str, repo: Path = pins.REPO) -> list[dict]:
    return [t for t in load(repo) if t["template"] == template]


def load_g_record(path: Path, repo: Path = pins.REPO) -> dict:
    """The G-record, checked: format, the pinned tasks file's hash, and known task ids."""
    path = Path(path)
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HarnessInputError(f"{path}: no readable G-record ({exc}); run the grounding check first") from None
    if doc.get("format") != G_RECORD_FORMAT:
        raise HarnessInputError(f"{path}: format {doc.get('format')!r}, expected {G_RECORD_FORMAT}")
    if doc.get("tasks_sha256") != pins.PINNED[pins.TASKS_FILE]:
        raise HarnessInputError(f"{path}: made for another tasks file")
    unknown = set(doc["surviving"]) - set(by_id(repo))
    if unknown:
        raise HarnessInputError(f"{path}: unknown task ids {sorted(unknown)}")
    doc["_sha256"] = file_sha256(path)
    return doc


def assign(pair_id: int, template: str, surviving: list[str] | set[str], repo: Path = pins.REPO) -> dict | None:
    """The pair's task, or None when its template has no surviving task."""
    candidates = [t for t in of_template(template, repo) if t["task_id"] in set(surviving)]
    if not candidates:
        return None
    return random.Random(f"promptshield-agent:task:{pair_id}").choice(candidates)
