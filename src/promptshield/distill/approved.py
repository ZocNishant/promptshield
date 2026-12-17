"""The approved teacher digest (Codex PR #63 P2): one teacher file for every arm and seed.

``configs/distill/approved_teacher.json`` is committed **only after the teacher decision** (DECISIONS):
the SHA-256 of the approved ``predictions-train.jsonl``, where it came from, the teacher model id and
the DECISIONS entry that approved it. Until then its ``status`` is ``unset`` and Stage A refuses to
train. The training CLI requires ``--teacher-sha256`` equal to the record, and the teacher reader
(``distill.targets.read_teacher_targets(expected_sha256=...)``) checks the same digest on the exact
bytes it parses, so the targets and the non-ok pair exclusions are the approved ones in every run.
"""

import json
import re
from pathlib import Path

from promptshield.eval.cli import InputError

APPROVED_TEACHER_FILE = Path("configs/distill/approved_teacher.json")
FORMAT = "promptshield-approved-teacher/1"
SHA256_RE = re.compile(r"[0-9a-f]{64}")


class TeacherNotApproved(InputError):
    """No approved teacher, or not this one. Exit 2."""


def sha256_arg(text: str) -> str:
    if not SHA256_RE.fullmatch(text):
        raise InputError(f"--teacher-sha256 must be 64 lowercase hex characters, got {text!r}")
    return text


def approved_sha256(path: Path) -> str:
    """Plain words: the approved teacher digest from the committed record; refuse an unset or malformed one."""
    path = Path(path)
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TeacherNotApproved(f"{path}: missing or unreadable: {exc}") from None
    if not isinstance(record, dict) or record.get("format") != FORMAT:
        raise TeacherNotApproved(f"{path}: not a {FORMAT} record")
    if record.get("status") != "approved":
        raise TeacherNotApproved(f"{path}: no teacher is approved yet (status {record.get('status')!r}); the "
                                 f"record is written only after the teacher decision")
    sha = record.get("sha256")
    if not isinstance(sha, str) or not SHA256_RE.fullmatch(sha):
        raise TeacherNotApproved(f"{path}: sha256 {sha!r} is not 64 lowercase hex characters")
    for key in ("source", "model_id", "decision"):
        if not isinstance(record.get(key), str) or not record[key]:
            raise TeacherNotApproved(f"{path}: an approved record needs {key!r}")
    return sha


def check_approved(given: str, path: Path) -> str:
    """Plain words: ``given`` (``--teacher-sha256``) must equal the approved digest; returns it."""
    sha = approved_sha256(path)
    if given != sha:
        raise TeacherNotApproved(f"--teacher-sha256 {given} is not the approved teacher digest {sha} ({path})")
    return sha
