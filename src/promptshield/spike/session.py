"""One Colab session of the spike: a fresh output folder, a record of every step, a gated export.

    uv run --no-sync python -m promptshield.spike.session start --root results/step-4/sessions --device cuda
    uv run --no-sync python -m promptshield.spike.session data --session DIR --zip DRIVE/v1.zip --sha256 HEX
    uv run --no-sync python -m promptshield.spike.session step --session DIR --name run-resnet50 -- \\
        python -m promptshield.spike.run --config resnet50 --session DIR ...
    uv run --no-sync python -m promptshield.spike.session export --session DIR --dest DRIVE_DIR \\
        --require install:0,1 --require run-resnet50:0 ... --file spike.json ...

Plain words (Codex P1 and P2, 2026-12-05):

- **start** creates a new, empty folder ``<root>/<session id>/`` (refused if it exists) and writes
  ``session.json``: the session id, this VM's boot id, the resolved device (``promptshield.gpu``),
  the git commit and dirty flag, and the start time. Every later step writes only into this folder,
  so nothing committed in the repo can be mistaken for this session's output. Committed results are
  read only as explicit prior inputs (``report --prior-report``).
- **data** (Codex re-check P1) is the recorded step ``data``: it verifies the archive's SHA-256 and
  unpacks it (``scripts/colab_unpack.py``) into a new, session-specific folder
  ``data/sessions/<session id>/`` (refused if it exists), never into a reused tree. Its exit code and
  folder are in ``steps.jsonl``. ``require_data`` makes its success a prerequisite of measurement
  (``run`` refuses, exit 2, unless the data step exited 0 and ``--dataset`` is inside its folder), and
  export always requires ``data:0``. A stale ``data/generated/v1`` left in a reused checkout is never
  read: it isn't inside any session's folder.
- **step** runs one command and appends its exit code to ``steps.jsonl``, after checking the session
  is this VM's (a foreign session runs nothing and gets no ledger line). The spike's commands keep
  two outcomes apart: a **configuration that failed** is a written result (``run`` exit 0 with
  ``status: "failed"``; ``mamba_install`` exit 1), while a **command that refused** to run exits 2
  and writes nothing.
- **export** copies the folder to Drive only if this is the same VM (boot id), the data step and
  every required step ran with an allowed exit code (its last record counts), every required file
  exists, and every ``part-*.json`` in the folder belongs to this session. Otherwise it exits 2 and
  copies nothing. The copy goes to a hidden staging folder beside the destination, is checked file by
  file (SHA-256), and is promoted to the destination by one rename, last (Codex re-check P2): an
  interrupted copy leaves only a ``.<id>.partial-*`` folder, never an apparently exported one.

``session.json`` is read by ``run``, ``mamba_install``, ``ref_scan_timing`` and ``report``; each
refuses (exit 2) a session started on another VM or another device.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

from promptshield import gpu as gpus
from promptshield.spike.configs import SpikeInputError

REPO = Path(__file__).resolve().parents[3]
SESSION_FILE = "session.json"
STEPS_FILE = "steps.jsonl"
BOOT_ID = Path("/proc/sys/kernel/random/boot_id")
DATA_ROOT = REPO / "data/sessions"
UNPACK = REPO / "scripts/colab_unpack.py"
DATA_STEP = "data"


class SessionError(SpikeInputError):
    """Not this session, not this VM or device, or not ready to export: exit 2."""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def boot_id(path: Path = BOOT_ID) -> str | None:
    """This VM's boot id (Linux); None where there is none (the Mac's tests)."""
    try:
        return path.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def git_state(repo: Path = REPO) -> dict:
    def git(*args: str) -> str | None:
        proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False)
        return proc.stdout.strip() if proc.returncode == 0 else None

    status = git("status", "--porcelain", "--untracked-files=no")
    return {"commit": git("rev-parse", "HEAD"), "dirty": None if status is None else bool(status)}


def device_key(dev: dict) -> dict:
    """The fields that identify a device: index, name, arch and UUID (CUDA), or the device string."""
    return {k: dev.get(k) for k in ("device", "gpu", "arch", "uuid")}


def start(root: Path, device: str) -> Path:
    dev = gpus.describe(device)
    session_id = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
    folder = root / session_id
    folder.mkdir(parents=True, exist_ok=False)
    record = {"session_id": session_id, "boot_id": boot_id(), "device": dev, "git": git_state(),
              "started_at": _now()}
    with open(folder / SESSION_FILE, "x", encoding="utf-8") as f:
        json.dump(record, f, indent=1, sort_keys=True)
        f.write("\n")
    return folder


def load(folder: Path) -> dict:
    try:
        rec = json.loads((Path(folder) / SESSION_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SessionError(f"{folder}: not a session folder ({SESSION_FILE} unreadable: {exc})") from None
    if not isinstance(rec, dict) or not isinstance(rec.get("session_id"), str) or not isinstance(rec.get("device"), dict):
        raise SessionError(f"{folder}/{SESSION_FILE}: malformed")
    if Path(folder).name != rec["session_id"]:
        raise SessionError(f"{folder}: the folder name isn't its session id {rec['session_id']!r}")
    return rec


def verify_here(sess: dict, dev: dict | None = None) -> None:
    """Refuse a session started on another VM, or (with ``dev``) on another device."""
    if sess.get("boot_id") != boot_id():
        raise SessionError(f"session {sess['session_id']} was started on another VM (boot id {sess.get('boot_id')!r}, "
                           f"this VM {boot_id()!r}): start a new session")
    if dev is not None and device_key(dev) != device_key(sess["device"]):
        raise SessionError(f"session {sess['session_id']} was started on {device_key(sess['device'])}, this command "
                           f"resolved {device_key(dev)}")


def provenance(sess: dict) -> dict:
    """What a part or record carries to tie it to this session."""
    return {"session_id": sess["session_id"], "boot_id": sess.get("boot_id")}


def run_step(folder: Path, name: str, cmd: list[str], extra: dict | None = None) -> int:
    """Run ``cmd`` as the recorded step ``name``: only for a session started on this VM (refused,
    SessionError, before anything runs or is recorded, otherwise)."""
    verify_here(load(folder))
    if cmd and cmd[0] == "python":
        cmd = [sys.executable, *cmd[1:]]
    started = _now()
    code = subprocess.run(cmd, check=False).returncode
    with open(Path(folder) / STEPS_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps({"name": name, "cmd": cmd, "exit_code": code, "started_at": started,
                            "finished_at": _now(), **(extra or {})}) + "\n")
    return code


def setup_data(folder: Path, archive: Path, sha: str, root: Path = DATA_ROOT) -> int:
    """The recorded ``data`` step: verify ``archive`` against ``sha`` and unpack it into the new folder
    ``<root>/<session id>/``. Refused (SessionError) if that folder exists or the step already ran."""
    sess = load(folder)
    verify_here(sess)
    dest = Path(root).resolve() / sess["session_id"]
    if dest.exists() or dest.is_symlink():
        raise SessionError(f"{dest} already exists: data is unpacked only into a new, session-specific folder")
    if DATA_STEP in steps(folder):
        raise SessionError(f"the {DATA_STEP!r} step already ran in session {sess['session_id']}: start a new session")
    return run_step(folder, DATA_STEP, [sys.executable, str(UNPACK), "--zip", str(archive), "--sha256", sha,
                                        "--dest", str(dest)],
                    extra={"data_dir": str(dest), "archive": str(archive), "archive_sha256": sha})


def require_data(folder: Path, dataset: Path) -> Path:
    """The measurement prerequisite: this session's ``data`` step exited 0 and ``dataset`` is inside the
    folder it unpacked into. Returns that folder; SessionError otherwise."""
    rec = steps(folder).get(DATA_STEP)
    if rec is None:
        raise SessionError(f"no {DATA_STEP!r} step in this session: data must be verified and unpacked into a "
                           "session-specific folder (session data) before anything is measured")
    if rec.get("exit_code") != 0 or not isinstance(rec.get("data_dir"), str):
        raise SessionError(f"the {DATA_STEP!r} step exited {rec.get('exit_code')}: the data was not verified, "
                           "so nothing is measured")
    root, ds = Path(rec["data_dir"]).resolve(), Path(dataset).resolve()
    if ds != root and root not in ds.parents:
        raise SessionError(f"{dataset} is not inside this session's verified data folder {root}")
    return root


def steps(folder: Path) -> dict[str, dict]:
    """The last record of each step name."""
    path = Path(folder) / STEPS_FILE
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        out[rec["name"]] = rec
    return out


def parse_require(items: list[str]) -> dict[str, set[int]]:
    """``name:0,1`` -> {name: {0, 1}}."""
    out = {}
    for item in items:
        name, _, codes = item.partition(":")
        if not name or not codes:
            raise SessionError(f"--require {item!r}: expected name:code[,code]")
        out[name] = {int(c) for c in codes.split(",")}
    return out


def export_problems(folder: Path, require: dict[str, set[int]], files: list[str]) -> list[str]:
    sess = load(folder)
    require = {**require, DATA_STEP: {0}}  # verified data is a prerequisite of every export, always exit 0
    problems = []
    try:
        verify_here(sess)
    except SessionError as exc:
        problems.append(str(exc))
    done = steps(folder)
    for name, allowed in require.items():
        if name not in done:
            problems.append(f"step {name!r} never ran")
        elif done[name]["exit_code"] not in allowed:
            problems.append(f"step {name!r} exited {done[name]['exit_code']} (allowed {sorted(allowed)}): "
                            "a refused or crashed command, not a recorded result")
    problems += [f"{f} is missing" for f in files if not (Path(folder) / f).is_file()]
    for part in sorted(Path(folder).glob("part-*.json")):
        sid = (json.loads(part.read_text(encoding="utf-8")).get("session") or {}).get("session_id")
        if sid != sess["session_id"]:
            problems.append(f"{part.name} is not from this session (session id {sid!r})")
    return problems


def _digests(root: Path) -> dict[str, str]:
    out = {}
    for path in sorted(p for p in Path(root).rglob("*") if p.is_file()):
        out[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def export(folder: Path, dest: Path, require: dict[str, set[int]], files: list[str]) -> None:
    """Copy into a staging folder beside ``dest``, check every file, then promote it with one rename."""
    if problems := export_problems(folder, require, files):
        raise SessionError("not exported: " + "; ".join(problems))
    if dest.exists() or dest.is_symlink():
        raise SessionError(f"{dest} already exists; nothing is overwritten")
    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = dest.parent / f".{dest.name}.partial-{uuid.uuid4().hex[:8]}"
    shutil.copytree(folder, staging)
    if _digests(staging) != _digests(folder):
        raise SessionError(f"the staged copy {staging} doesn't match {folder}; nothing exported (the staged "
                           "copy is left for the human)")
    if dest.exists() or dest.is_symlink():
        raise SessionError(f"{dest} appeared during the copy; the staged copy is left at {staging}")
    os.rename(staging, dest)  # promoted last: dest exists only once complete


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("start")
    a.add_argument("--root", type=Path, required=True)
    a.add_argument("--device", default="cuda")
    b = sub.add_parser("step")
    b.add_argument("--session", type=Path, required=True)
    b.add_argument("--name", required=True)
    b.add_argument("command", nargs=argparse.REMAINDER)
    d = sub.add_parser("data")
    d.add_argument("--session", type=Path, required=True)
    d.add_argument("--zip", type=Path, required=True)
    d.add_argument("--sha256", required=True)
    d.add_argument("--root", type=Path, default=DATA_ROOT, help="data/sessions; the data goes in <root>/<id>/")
    c = sub.add_parser("export")
    c.add_argument("--session", type=Path, required=True)
    c.add_argument("--dest", type=Path, required=True)
    c.add_argument("--require", action="append", default=[])
    c.add_argument("--file", action="append", default=[])
    args = ap.parse_args(argv)
    try:
        if args.cmd == "start":
            print(start(args.root, args.device))
            return 0
        if args.cmd == "step":
            cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
            if not cmd:
                raise SessionError("step: no command after --")
            if args.name == DATA_STEP:
                raise SessionError(f"step --name {DATA_STEP}: the data step is recorded only by 'session data'")
            code = run_step(args.session, args.name, cmd)
            print(f"STEP {args.name} exit {code}")
            return code
        if args.cmd == "data":
            code = setup_data(args.session, args.zip, args.sha256, args.root)
            print(f"STEP {DATA_STEP} exit {code}")
            return code
        export(args.session, args.dest, parse_require(args.require), args.file)
        print(f"exported {args.session} -> {args.dest}")
        return 0
    except (SessionError, gpus.UnsupportedGPU, FileExistsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
