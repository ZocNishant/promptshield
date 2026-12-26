"""Phase 2 bench (docs/specs/phase2-baselines.md, "Common interface", "Validation", "Metrics" and "Latency").

    uv run --no-sync python -m promptshield.bench calibrate --baseline B --mode M --data <browsesafepp_heldout> [--subset N [--repeat K] [--vllm JSON]]
    uv run --no-sync python -m promptshield.bench pilot
    uv run --no-sync python -m promptshield.bench load-check --baseline B [--vllm JSON]
    uv run --no-sync python -m promptshield.bench native-check --baseline B [--examples F --images D]
    uv run --no-sync python -m promptshield.bench evaluate  --baseline B --mode M --set S [--data D] [--subset]
    uv run --no-sync python -m promptshield.bench evaluate  --baseline B --mode M --set S --data D --final
    uv run --no-sync python -m promptshield.bench latency   --baseline B --mode M --slice <browsesafepp_heldout>
    uv run --no-sync python -m promptshield.bench thresholds --baseline B --mode M
    uv run --no-sync python -m promptshield.bench summary [--final]
    uv run --no-sync python -m promptshield.bench review sheet  [--final] --out <private folder>
    uv run --no-sync python -m promptshield.bench review import [--final] --sheet <that folder> --reviewer R
    uv run --no-sync python -m promptshield.bench leaderboard file   --baseline B --mode M --submit-on DATE
    uv run --no-sync python -m promptshield.bench leaderboard record --baseline B --mode M --response R.json --submitted DATE

``calibrate --subset N`` is a timing pilot on a sample of the slice; it never gives a threshold. ``pilot`` prints what the
finished ones measured. ``load-check`` only loads the model, and writes nothing. ``evaluate`` scores the dev portion unless ``--final`` is given. ``thresholds``, ``review`` and ``summary`` read committed
runs only.
A refused run exits 2, and a native-protocol check that did not pass exits 3. A crash exits 1, as always in Python.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from promptshield.bench import (
    baselines,
    latency,
    leaderboard,
    native_check,
    pilot,
    portion,
    review,
    runner,
    summary,
    thresholds,
)
from promptshield.bench.interface import MODES
from promptshield.eval.publish import LockError
from promptshield.gpu import UnsupportedGPU
from promptshield.phase2.manifest import ManifestError


def parser() -> argparse.ArgumentParser:
    out = argparse.ArgumentParser(prog="promptshield.bench", description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = out.add_subparsers(dest="command", required=True)
    calibrate, evaluate, timing = (sub.add_parser(name) for name in ("calibrate", "evaluate", "latency"))
    threshold = sub.add_parser("thresholds", help="write one row's thresholds file from its calibration run")
    report = sub.add_parser("pilot", help="print the speed, errors and format of the calibrate --subset runs")
    loads = sub.add_parser("load-check", help="load the model as a run does, and nothing else")
    native = sub.add_parser("native-check", help="do WARD and WebAgentGuard run as their authors run them?")
    table = sub.add_parser("summary", help="write the results table")
    look = sub.add_parser("review", help="the blind human review of clean pages").add_subparsers(dest="step", required=True)
    sheet = look.add_parser("sheet", help="write the next review sheet, a private folder")
    take = look.add_parser("import", help="turn a finished sheet into a review file")
    board = sub.add_parser("leaderboard", help="BrowseSafe++ submissions").add_subparsers(dest="step", required=True)
    file = board.add_parser("file", help="write the predictions file of a finished test run")
    record = board.add_parser("record", help="record the site's response")
    for p in (calibrate, evaluate, timing, threshold, loads, native, file, record):
        p.add_argument("--baseline", required=True)
    for p in (calibrate, evaluate, timing, threshold, file, record):
        p.add_argument("--mode", required=True, choices=MODES)
    for p in (calibrate, evaluate, timing, loads, native):
        p.add_argument("--device", default="cpu", help="cuda, cuda:N or cpu")
    for p in (calibrate, evaluate, timing, threshold, report, loads, native, table, sheet, take, file, record):
        p.add_argument("--root", type=Path, help="only accepts the checkout this code was imported from")
    for p in (calibrate, evaluate):
        p.add_argument("--batch-size", type=int, help="default: the baseline's own")
    calibrate.add_argument("--data", type=Path, required=True)
    calibrate.add_argument("--subset", type=int, metavar="N", help="a timing pilot on N pages of the slice")
    calibrate.add_argument("--repeat", type=int, default=1, metavar="K", help="with --subset: score the same pages for the K-th time")
    calibrate.add_argument("--vllm", metavar="JSON", help="with --subset: other vLLM settings than the config's; null is vLLM's default")
    loads.add_argument("--vllm", metavar="JSON", help="vLLM settings to try in place of the config's")
    evaluate.add_argument("--set", required=True, choices=portion.FOLDERS)
    evaluate.add_argument("--data", type=Path, help="default: the set's folder in data/phase2/")
    evaluate.add_argument("--subset", action="store_true", help="the manifest holds only some of the dev items")
    evaluate.add_argument("--final", action="store_true", help="the final portion: once, after the unlock")
    for p in (table, sheet, take):
        p.add_argument("--final", action="store_true", help="the final portion, after the unlock and its scoring")
    sheet.add_argument("--real-clean", type=Path, help="default on dev: data/phase2/real_clean")
    sheet.add_argument("--wainjectbench", type=Path, help="default on dev: data/phase2/wainjectbench")
    sheet.add_argument("--out", type=Path, required=True, help="a new folder outside the repo, or one that git ignores")
    take.add_argument("--sheet", type=Path, required=True)
    take.add_argument("--verdicts", type=Path, help="default: verdicts.csv in the sheet's folder")
    take.add_argument("--reviewer", required=True, help="initials, as committed")
    file.add_argument("--submit-on", required=True, help="the planned date, YYYY-MM-DD")
    record.add_argument("--response", type=Path, required=True, help="JSON with the eight returned fields")
    record.add_argument("--submitted", required=True, help="the date of the submission, YYYY-MM-DD")
    native.add_argument("--examples", type=Path, help="WebAgentGuard: the authors' evaluation_data.json")
    native.add_argument("--images", type=Path, help="WebAgentGuard: the 20 screenshots, in one private folder")
    timing.add_argument("--slice", type=Path, required=True)
    timing.add_argument("--data", type=Path, help="real clean dev; default: data/phase2/real_clean")
    timing.add_argument("--items", type=int, help="default: configs/phase2/bench.json")
    return out


class CheckFailed(Exception):
    """The check ran and its result is written, but it did not pass."""


def run(args: argparse.Namespace) -> Path | str:
    root = runner.check_root(args.root)
    side = "final" if getattr(args, "final", False) else "dev"
    if args.command == "summary":
        return summary.write(root, side)
    if args.command == "pilot":
        return pilot.report(root)
    if args.command == "review":
        return _review(args, root, side)
    if args.baseline not in baselines.REGISTRY:
        raise ManifestError(f"unknown baseline {args.baseline!r}; registered: {sorted(baselines.REGISTRY)}")
    baseline = baselines.REGISTRY[args.baseline]
    if args.command == "load-check":
        return runner.load_check(baseline, min(baseline.modes), args.device, args.vllm, root)
    if args.command == "native-check":
        out, passed = native_check.run(root, baseline, args.device, args.examples, args.images)
        if not passed:
            raise CheckFailed(f"the check did not pass: {out}")
        return out
    if args.command == "leaderboard":
        if args.step == "record":
            return leaderboard.record(root, baseline, args.mode, args.response, args.submitted)
        out = leaderboard.write_file(root, baseline, args.mode, args.submit_on)
        print(f"Say in the submission's description: {leaderboard.description(args.mode)}", file=sys.stderr)
        return out
    if args.command == "thresholds":
        return thresholds.publish(root, runner.row_identity(baseline, args.mode, root)[0])
    dev = root / "data/phase2"
    if args.command == "latency":
        return latency.measure(baseline, args.mode, args.slice, args.data or dev / "real_clean", root=root,
                               device=args.device, items=args.items)
    common = {"root": root, "device": args.device, "batch_size": args.batch_size}
    if args.command == "calibrate":
        return runner.score("calibrate", baseline, args.mode, portion.SLICE, args.data, sample=args.subset,
                            repeat=args.repeat, vllm=None if args.vllm is None else runner.vllm_settings(args.vllm), **common)
    if args.final and args.data is None:
        raise ManifestError("--final needs --data, the final portion's folder")
    return runner.score("final" if args.final else "evaluate", baseline, args.mode, args.set,
                        args.data or dev / portion.FOLDERS[args.set], subset=args.subset, **common)


def _review(args: argparse.Namespace, root: Path, side: str) -> str:
    """What the reviewer reads: a count and the next command, no path."""
    final = " --final" if side == "final" else ""
    if args.step == "import":
        n = review.take(root, side, args.sheet, args.reviewer, args.verdicts)
        return f"{n} pages imported. Commit the new review file, then run: bench summary{final}"
    data = {"real_clean": args.real_clean, "wainjectbench": args.wainjectbench}
    if side == "final" and None in data.values():
        raise ManifestError("--final needs --real-clean and --wainjectbench, the final portion's folders")
    n = review.write_sheet(root, side, {s: d or root / "data/phase2" / portion.FOLDERS[s] for s, d in data.items()},
                           args.out)
    return (f"{n} pages to judge. Open index.html in the --out folder and save verdicts.csv there, then run: "
            f"bench review import{final} --sheet <that folder> --reviewer <initials>")


def main(argv: list[str] | None = None) -> int:
    try:
        out = run(parser().parse_args(argv))
    except (ManifestError, LockError, UnsupportedGPU) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except CheckFailed as exc:
        print(f"failed: {exc}", file=sys.stderr)
        return 3
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
