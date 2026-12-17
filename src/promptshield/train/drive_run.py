"""A student run's folder on Drive: reused only if finished and verified; DONE is written last.

    python -m promptshield.train.drive_run prepare --run-dir <Drive>/v2-distill/students/<run> --stamp <UTC stamp>
    python -m promptshield.train.drive_run finish --run-dir <Drive>/.../<run> --results <VM results> \\
        --checkpoints <VM checkpoints>

Plain words (DECISIONS: no mid-run resume). A run trains on the VM, outside the git checkout, and its
outputs are copied to Drive only at the end. An interrupted run is discarded and rerun from scratch, so
every reported result comes from a single uninterrupted run.

- ``prepare`` (before training): a run folder with a **verified** ``DONE.json`` is a finished run and is
  refused (exit 2; nothing is moved). Any other existing run folder (no marker, a torn marker, or files
  that don't match it) is never reused: it is renamed to ``<run>.aborted-<stamp>`` next to it, and the
  run starts fresh from update 0.
- ``finish`` (after training): copies every output to ``<run>/results`` and ``<run>/checkpoints``,
  reads each copy back and checks its SHA-256 against the VM file, checks that ``model.pt`` is the
  weights ``run.json`` records, and only then writes ``DONE.json`` (temporary name, then rename), which
  lists every copied file and its SHA-256. Required: ``predictions-val.jsonl``, ``val_threshold.json``
  and ``run.json`` (results); ``model.pt`` and ``train_log.jsonl`` (checkpoints).

Exit codes: 0 done; 1 internal failure; 2 refused (a finished run, a missing output, a copy that differs).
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
FORMAT = "promptshield-student-run-done/1"
REQUIRED = {"results": ("predictions-val.jsonl", "val_threshold.json", "run.json"),
            "checkpoints": ("model.pt", "train_log.jsonl")}
SKIP = {".lock"}  # the VM-local output lock is not an output


class RunFolderRefused(cli.InputError):
    """A finished run, a missing output or a copy that differs. Exit 2."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verified_done(run_dir: Path) -> dict | None:
    """The DONE record if it parses and every file it lists is present with its recorded SHA-256, else None."""
    path = Path(run_dir) / DONE
    try:
        done = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    files = done.get("files") if isinstance(done, dict) and done.get("format") == FORMAT else None
    if not isinstance(files, dict) or not files:
        return None
    for part, names in REQUIRED.items():
        if any(f"{part}/{n}" not in files for n in names):
            return None
    for rel, sha in files.items():
        p = Path(run_dir) / rel
        if not p.is_file() or _sha256(p) != sha:
            return None
    return done


def prepare(run_dir: Path, stamp: str) -> Path | None:
    """Before training: refuse a finished run; move any other existing run folder aside. Returns where it went."""
    run_dir = Path(run_dir)
    if not run_dir.exists():
        return None
    if verified_done(run_dir) is not None:
        raise RunFolderRefused(f"{run_dir}: a finished run (verified {DONE}); it is never rerun. Choose another "
                               f"arm/seed, or move the folder aside by hand and record why in DECISIONS.")
    aborted = run_dir.with_name(f"{run_dir.name}.aborted-{stamp}")
    if aborted.exists():
        raise RunFolderRefused(f"{aborted} already exists; use a new stamp")
    run_dir.rename(aborted)
    return aborted


def finish(run_dir: Path, results: Path, checkpoints: Path) -> dict:
    """After training: copy every output into ``run_dir``, verify each copy's SHA-256, then write DONE last."""
    run_dir = Path(run_dir)
    if (run_dir / DONE).exists():
        raise RunFolderRefused(f"{run_dir / DONE} already exists")
    sources = {"results": Path(results), "checkpoints": Path(checkpoints)}
    for part, names in REQUIRED.items():
        for name in names:
            if not (sources[part] / name).is_file():
                raise RunFolderRefused(f"missing output {sources[part] / name}: the run did not finish")
    run = json.loads((sources["results"] / "run.json").read_text(encoding="utf-8"))
    if _sha256(sources["checkpoints"] / "model.pt") != run.get("checkpoint_sha256"):
        raise RunFolderRefused(f"{sources['checkpoints'] / 'model.pt'} is not the weights run.json records")
    files: dict[str, str] = {}
    for part, src_root in sources.items():
        for src in sorted(p for p in src_root.rglob("*") if p.is_file() and p.name not in SKIP):
            rel = f"{part}/{src.relative_to(src_root).as_posix()}"
            dst = run_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            want, got = _sha256(src), _sha256(dst)
            if got != want:
                raise RunFolderRefused(f"the copy {dst} differs from {src} ({got} != {want}); not marked done")
            files[rel] = want
    done = {"format": FORMAT, "files": files, "weights_sha256": files["checkpoints/model.pt"],
            "run_json_sha256": files["results/run.json"], "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "note": "single uninterrupted run (no mid-run resume)"}
    tmp = run_dir / f".tmp-{uuid.uuid4().hex}-{DONE}"
    tmp.write_text(json.dumps(done, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, run_dir / DONE)
    if verified_done(run_dir) is None:
        raise RunFolderRefused(f"{run_dir / DONE} does not verify after writing")
    return done


def main(argv: list[str] | None = None) -> int:
    def body() -> None:
        p = cli.parser("python -m promptshield.train.drive_run", "A student run's Drive folder: prepare or finish.")
        sub = p.add_subparsers(dest="command", required=True)
        pp = sub.add_parser("prepare", help="before training: refuse a finished run, move any other aside")
        pp.add_argument("--run-dir", type=Path, required=True)
        pp.add_argument("--stamp", required=True)
        pf = sub.add_parser("finish", help="after training: copy, verify, then write DONE.json last")
        pf.add_argument("--run-dir", type=Path, required=True)
        pf.add_argument("--results", type=Path, required=True)
        pf.add_argument("--checkpoints", type=Path, required=True)
        args = p.parse_args(argv)
        if args.command == "prepare":
            moved = prepare(args.run_dir, args.stamp)
            print(f"moved the unfinished run folder to {moved}; starting fresh from update 0" if moved
                  else f"{args.run_dir}: no earlier run folder; starting fresh")
        else:
            done = finish(args.run_dir, args.results, args.checkpoints)
            print(f"copied and verified {len(done['files'])} files; wrote {args.run_dir / DONE} last")

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
