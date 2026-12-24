"""Phase 2 bench (docs/specs/phase2-baselines.md, "Common interface", "Validation", "Metrics" and "Latency").

    uv run --no-sync python -m promptshield.bench calibrate --baseline B --mode M --data <browsesafepp_heldout>
    uv run --no-sync python -m promptshield.bench evaluate  --baseline B --mode M --set S [--data D] [--subset]
    uv run --no-sync python -m promptshield.bench evaluate  --baseline B --mode M --set S --data D --final
    uv run --no-sync python -m promptshield.bench latency   --baseline B --mode M --slice <browsesafepp_heldout>
    uv run --no-sync python -m promptshield.bench thresholds --baseline B --mode M
    uv run --no-sync python -m promptshield.bench summary

``evaluate`` scores the dev portion unless ``--final`` is given. ``thresholds`` and ``summary`` read committed runs only.
A refused run exits 2.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from promptshield.bench import baselines, latency, portion, runner, summary, thresholds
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
    table = sub.add_parser("summary", help="write the results table of the dev portion")
    for p in (calibrate, evaluate, timing, threshold):
        p.add_argument("--baseline", required=True)
        p.add_argument("--mode", required=True, choices=MODES)
    for p in (calibrate, evaluate, timing):
        p.add_argument("--device", default="cpu", help="cuda, cuda:N or cpu")
    for p in (calibrate, evaluate, timing, threshold, table):
        p.add_argument("--root", type=Path, help="only accepts the checkout this code was imported from")
    for p in (calibrate, evaluate):
        p.add_argument("--batch-size", type=int, default=1)
    calibrate.add_argument("--data", type=Path, required=True)
    evaluate.add_argument("--set", required=True, choices=portion.FOLDERS)
    evaluate.add_argument("--data", type=Path, help="default: the set's folder in data/phase2/")
    evaluate.add_argument("--subset", action="store_true", help="the manifest holds only some of the dev items")
    evaluate.add_argument("--final", action="store_true", help="the final portion: once, after the unlock")
    timing.add_argument("--slice", type=Path, required=True)
    timing.add_argument("--data", type=Path, help="real clean dev; default: data/phase2/real_clean")
    timing.add_argument("--items", type=int, help="default: configs/phase2/bench.json")
    return out


def run(args: argparse.Namespace) -> Path:
    root = runner.check_root(args.root)
    if args.command == "summary":
        return summary.write(root)
    if args.baseline not in baselines.REGISTRY:
        raise ManifestError(f"unknown baseline {args.baseline!r}; registered: {sorted(baselines.REGISTRY)}")
    baseline = baselines.REGISTRY[args.baseline]
    if args.command == "thresholds":
        return thresholds.publish(root, runner.row_identity(baseline, args.mode, root)[0])
    dev = root / "data/phase2"
    if args.command == "latency":
        return latency.measure(baseline, args.mode, args.slice, args.data or dev / "real_clean", root=root,
                               device=args.device, items=args.items)
    common = {"root": root, "device": args.device, "batch_size": args.batch_size}
    if args.command == "calibrate":
        return runner.score("calibrate", baseline, args.mode, portion.SLICE, args.data, **common)
    if args.final and args.data is None:
        raise ManifestError("--final needs --data, the final portion's folder")
    return runner.score("final" if args.final else "evaluate", baseline, args.mode, args.set,
                        args.data or dev / portion.FOLDERS[args.set], subset=args.subset, **common)


def main(argv: list[str] | None = None) -> int:
    try:
        out = run(parser().parse_args(argv))
    except (ManifestError, LockError, UnsupportedGPU) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
