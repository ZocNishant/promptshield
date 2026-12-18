"""Student run attempts: every attempt writes to a fresh, unique folder; nothing is ever reused.

    python -m promptshield.train.drive_run check  --run-dir <Drive>/v2-distill/students/<arm>-s<seed>
    python -m promptshield.train.drive_run finish --dest <Drive>/.../<arm>-s<seed>/attempt-<UTC> \\
        --results <VM attempt>/results --checkpoints <VM attempt>/checkpoints
    python -m promptshield.train.drive_run select --run-dir <Drive>/v2-distill/students/<arm>-s<seed>

Plain words (DECISIONS: no mid-run resume). An interrupted attempt is discarded and the run is redone
from scratch, so every reported result comes from a single uninterrupted run. The rule is one fresh
folder per attempt, locally and on Drive: ``<arm>-s<seed>/attempt-<UTC timestamp>/``. No folder is
ever written into twice.

- **Local:** the notebook creates a new attempt folder under ``/content/runs/<arm>-s<seed>/`` at each
  launch (it refuses an existing name) and ignores any older ones.
- ``check`` (before training): refuses if the run already has a finished attempt (a verified
  ``DONE.json``). Another finished attempt would make ``select`` ambiguous.
- ``finish`` (after training): creates the Drive attempt folder, refusing if it exists, and copies
  every output into it. Then, after the last write, it verifies the **whole bundle** on the destination
  against the manifest of the VM files, and only if that passes writes ``DONE.json`` (temporary name,
  then rename). On any failure there is no ``DONE.json``, and that attempt folder is never used again:
  the run is redone as a new attempt.
- **The bundle:** exactly the manifest's files, with no missing and no extra files. It must include
  ``results/{predictions-val.jsonl, val_threshold.json, run.json}`` and
  ``checkpoints/{model.pt, patch_grids-val.npz, train_log.jsonl}``. ``model.pt`` must hash to
  ``run.json``'s ``checkpoint_sha256``. ``patch_grids-val.npz`` must hash to
  ``run.json``'s ``patch_grids_sha256.val`` and to the val predictions header's ``patch_grids_sha256``.
- ``select`` (downstream readers): the single attempt with a verified ``DONE.json``. It refuses if
  there are none, or if there is more than one for the same arm and seed.

Exit codes: 0 done; 1 internal failure; 2 refused.
"""

import hashlib
import json
import os
import shutil
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

from promptshield.eval import cli

DONE = "DONE.json"
FORMAT = "promptshield-student-attempt-done/1"
ATTEMPT_PREFIX = "attempt-"
REQUIRED = {"results": ("predictions-val.jsonl", "val_threshold.json", "run.json"),
            "checkpoints": ("model.pt", "patch_grids-val.npz", "train_log.jsonl")}
SKIP = {".lock"}  # the VM-local output lock is not an output


class AttemptRefused(cli.InputError):
    """A destination that exists, a missing or mismatched output, or an ambiguous run. Exit 2."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def attempt_name(now: datetime | None = None) -> str:
    """``attempt-<UTC timestamp to the microsecond>``."""
    return ATTEMPT_PREFIX + (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%S%fZ")


def _bundle_files(root: Path) -> list[str]:
    """Every file under ``root`` but ``DONE.json`` and dot-files, as ``part/name`` paths."""
    return sorted(p.relative_to(root).as_posix() for p in Path(root).rglob("*")
                  if p.is_file() and p.name != DONE and not p.name.startswith("."))


def bundle_problems(root: Path, manifest: dict[str, str]) -> list[str]:
    """Plain words: what is wrong with the bundle at ``root`` against ``manifest`` (empty: it verifies)."""
    root = Path(root)
    return _problems(manifest, lambda rel: root / rel, set(_bundle_files(root)))


def _problems(manifest: dict[str, str], path_of, present: set[str]) -> list[str]:
    problems = []
    for part, names in REQUIRED.items():
        problems += [f"missing required {part}/{n}" for n in names if f"{part}/{n}" not in manifest]
    problems += [f"extra file {rel} (not in the manifest)" for rel in sorted(present - set(manifest))]
    for rel, sha in sorted(manifest.items()):
        p = path_of(rel)
        if not p.is_file():
            problems.append(f"missing {rel}")
        elif _sha256(p) != sha:
            problems.append(f"{rel} does not hash to {sha}")
    if problems:
        return problems
    try:
        run = json.loads(path_of("results/run.json").read_text(encoding="utf-8"))
        header = json.loads(path_of("results/predictions-val.jsonl").read_text(encoding="utf-8").split("\n", 1)[0])
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, IndexError) as exc:
        return [f"unreadable run.json or val predictions header: {exc}"]
    grid = manifest["checkpoints/patch_grids-val.npz"]
    if manifest["checkpoints/model.pt"] != run.get("checkpoint_sha256"):
        problems.append("checkpoints/model.pt is not run.json's checkpoint_sha256")
    if grid != (run.get("patch_grids_sha256") or {}).get("val"):
        problems.append("checkpoints/patch_grids-val.npz is not run.json's patch_grids_sha256.val")
    if grid != (header.get("extra") or {}).get("patch_grids_sha256"):
        problems.append("checkpoints/patch_grids-val.npz is not the val predictions header's patch_grids_sha256")
    return problems


def verified_done(attempt: Path) -> dict | None:
    """The attempt's DONE record if it parses and its bundle verifies against it, else None."""
    try:
        done = json.loads((Path(attempt) / DONE).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(done, dict) or done.get("format") != FORMAT or not isinstance(done.get("files"), dict):
        return None
    return done if not bundle_problems(attempt, done["files"]) else None


def finished_attempts(run_dir: Path) -> list[Path]:
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        return []
    return sorted(p for p in run_dir.iterdir()
                  if p.is_dir() and p.name.startswith(ATTEMPT_PREFIX) and verified_done(p) is not None)


def check(run_dir: Path) -> None:
    """Before training: refuse if this arm and seed already have a finished attempt."""
    done = finished_attempts(run_dir)
    if done:
        raise AttemptRefused(f"{run_dir}: already finished ({done[0].name}); a second finished attempt would be "
                             f"ambiguous. Choose another arm/seed, or record in DECISIONS why it is redone.")


def select(run_dir: Path) -> Path:
    """Downstream: the single attempt with a verified DONE; refuse none or more than one."""
    done = finished_attempts(run_dir)
    if not done:
        raise AttemptRefused(f"{run_dir}: no attempt with a verified {DONE}")
    if len(done) > 1:
        raise AttemptRefused(f"{run_dir}: {len(done)} finished attempts ({[p.name for p in done]}); refusing to choose")
    return done[0]


def finish(dest: Path, results: Path, checkpoints: Path) -> dict:
    """After training: copy into a new attempt folder, verify the whole bundle there, then write DONE last."""
    dest = Path(dest)
    if not dest.name.startswith(ATTEMPT_PREFIX):
        raise AttemptRefused(f"{dest}: an attempt folder is named {ATTEMPT_PREFIX}<UTC timestamp>")
    sources = {"results": Path(results), "checkpoints": Path(checkpoints)}
    manifest: dict[str, str] = {}
    for part, src_root in sources.items():
        if not src_root.is_dir():
            raise AttemptRefused(f"missing {src_root}: the run did not finish")
        for src in sorted(p for p in src_root.rglob("*") if p.is_file() and p.name not in SKIP):
            manifest[f"{part}/{src.relative_to(src_root).as_posix()}"] = _sha256(src)

    def vm_path(rel: str) -> Path:
        part, _, sub = rel.partition("/")
        return sources[part] / sub

    problems = _problems(manifest, vm_path, set(manifest))  # the VM side first: a complete, consistent bundle
    if problems:
        raise AttemptRefused(f"the VM outputs are not a complete bundle: {problems}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        dest.mkdir()  # never into an existing folder
    except FileExistsError:
        raise AttemptRefused(f"{dest} already exists; every attempt publishes to a new folder") from None
    for rel in manifest:
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(vm_path(rel), target)
    problems = bundle_problems(dest, manifest)  # the whole destination, after the last write
    if problems:
        raise AttemptRefused(f"{dest}: the copy does not verify, so no {DONE}: {problems}. Redo the run as a new attempt.")
    done = {"format": FORMAT, "files": manifest, "weights_sha256": manifest["checkpoints/model.pt"],
            "run_json_sha256": manifest["results/run.json"], "attempt": dest.name,
            "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "note": "single uninterrupted run (no mid-run resume)"}
    tmp = dest / f".tmp-{uuid.uuid4().hex}-{DONE}"
    tmp.write_text(json.dumps(done, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, dest / DONE)
    return done


def main(argv: list[str] | None = None) -> int:
    def body() -> None:
        p = cli.parser("python -m promptshield.train.drive_run", "Student run attempts: check, finish, select.")
        sub = p.add_subparsers(dest="command", required=True)
        pc = sub.add_parser("check", help="before training: refuse if the run already has a finished attempt")
        pc.add_argument("--run-dir", type=Path, required=True)
        pf = sub.add_parser("finish", help="after training: copy to a new attempt folder, verify, then DONE.json last")
        pf.add_argument("--dest", type=Path, required=True)
        pf.add_argument("--results", type=Path, required=True)
        pf.add_argument("--checkpoints", type=Path, required=True)
        ps = sub.add_parser("select", help="the single finished attempt of a run")
        ps.add_argument("--run-dir", type=Path, required=True)
        args = p.parse_args(argv)
        if args.command == "check":
            check(args.run_dir)
            print(f"{args.run_dir}: no finished attempt; a new attempt may start")
        elif args.command == "finish":
            done = finish(args.dest, args.results, args.checkpoints)
            print(f"copied and verified {len(done['files'])} files; wrote {args.dest / DONE} last")
        else:
            print(select(args.run_dir))

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
