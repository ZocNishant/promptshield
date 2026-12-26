"""Every row's committed evaluation runs on one portion, read from ``HEAD`` and checked. The review sheet and the results
table both start here, so they always see the same runs.

- **dev:** the registered rows, with whatever sets are finished.
- **final:** the rows of the unlock file, and every set that the spec plans for them must be finished.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from promptshield.bench import baselines, predictions, runner, runs, thresholds
from promptshield.bench import portion as pt
from promptshield.bench.interface import MODES
from promptshield.phase2 import final_guard as fg
from promptshield.phase2.manifest import ManifestError
from promptshield.phase2.split import DEV_FILE, FINAL_FILE, parse_json, parse_splits

CLEAN_SETS = ("real_clean", "wainjectbench")  # the sets with clean pages, which a human reviews


@dataclass
class Row:
    baseline: baselines.Baseline
    mode: str
    identity: dict  # without the threshold
    t: float | None = None
    thresholds: dict | None = None  # the thresholds file
    thresholds_sha256: str | None = None
    status: dict[str, dict] = field(default_factory=dict)  # set -> status and counts
    found: dict[str, dict[str, dict]] = field(default_factory=dict)  # finished set -> item id -> prediction row

    @property
    def label(self) -> str:
        if self.submitted:
            return f"{self.baseline.name} ({self.mode})"
        return f"{self.baseline.name} ({self.mode.replace('+', ' + ')} ablation)"

    @property
    def submitted(self) -> bool:
        """Whether this is the baseline's own mode, which goes to the BrowseSafe++ leaderboard."""
        return submitted(self.baseline, self.mode)


@dataclass(frozen=True)
class Scored:
    root: Path
    portion: str
    split: dict  # the portion's split file
    split_sha256: str
    capture: dict
    unlock: dict | None  # final only
    rows: list[Row]


def submitted(baseline: baselines.Baseline, mode: str) -> bool:
    return mode == "native" or len(baseline.modes) == 1


def planned(baseline: baselines.Baseline, mode: str) -> list[str]:
    """The sets that the spec plans for a row (Input modes): an ablation without HTML and task is for WAInjectBench only."""
    return [s for s in fg.SETS if s == "real_clean" or (s == "wainjectbench" and not MODES[mode])
            or (s == "vpibench" and submitted(baseline, mode))]


def clean_items(split: dict, set_name: str) -> list[dict]:
    return [i for i in split["sets"][set_name]["items"] if set_name == "real_clean" or i["type"] == "clean"]


def _inputs(split: dict, set_name: str) -> dict[str, dict[str, str]]:
    """Item id -> the input hashes that the split file knows."""
    if set_name == "vpibench":
        return {c["id"]: {"screenshot": c["image_sha256"]} for c in split["sets"][set_name]["cases"]}
    return {i["id"]: {"screenshot": i["sha256"]} | ({"html": i["html_sha256"]} if set_name == "real_clean" else {})
            for i in split["sets"][set_name]["items"]}


def _read_run(world: Scored, rel: str, set_name: str, expected: dict, t: float) -> tuple[dict, dict[str, dict]]:
    """(status and counts, id -> row) of one evaluation run."""
    rows, digest = runs.read_predictions(world.root, rel, expected | {"set": set_name}, t)
    got, inputs = {r["id"]: r["input_sha256"] for r in rows}, _inputs(world.split, set_name)
    if set(got) != set(inputs) or any(
            not isinstance(got[i], dict) or got[i].get(k) != v for i, shas in inputs.items() for k, v in shas.items()):
        raise ManifestError(f"{rel}: the predictions are not exactly the items of the {world.portion} split")
    errors = sum(r["status"] == "error" for r in rows)
    return ({"status": "done", "n_items": len(rows), "n_failed": errors,
             "valid": predictions.is_valid(errors, len(rows)), "predictions_sha256": digest}, {r["id"]: r for r in rows})


def _manifest_sha256(world: Scored, set_name: str) -> str | None:
    """The input manifest that a run of the full set must name; ``None`` if nothing in the repo pins it."""
    if world.unlock:
        return world.unlock["final_manifests"][set_name]
    return world.capture["dev_manifest_sha256"] if set_name == "real_clean" else None


def _read_row(world: Scored, baseline: baselines.Baseline, mode: str) -> Row:
    row = Row(baseline, mode, runner.row_identity(baseline, mode, world.root)[0])
    own = f"{runner.RESULTS}/{baseline.name}/{mode}"
    calibrated = runs.exists(world.root, f"{own}/{pt.SLICE}")
    folders = {s: f"{own}/{s}" for s in fg.SETS}

    def load() -> None:
        row.t, row.thresholds_sha256 = thresholds.load(world.root, row.identity)
        row.thresholds = parse_json(
            fg._at_head(world.root, thresholds.path(Path(), baseline.name, mode).as_posix()), "thresholds")

    if world.unlock:
        load()  # the thresholds are part of the name of a final run's folder
        guard_row = row.identity | {"thresholds_sha256": row.thresholds_sha256}
        fg.check_row(guard_row, world.unlock["rows"])
        folders = {s: fg.final_folder(Path(), guard_row, s).as_posix() for s in fg.SETS}
    done = [s for s in fg.SETS if runs.exists(world.root, folders[s])]
    if world.unlock and (missing := [s for s in planned(baseline, mode) if s not in done]):
        raise ManifestError(f"{row.label}: no finished final run on {missing}")
    if not world.unlock and (done or (calibrated and thresholds.path(world.root, baseline.name, mode).exists())):
        load()
    for name in fg.SETS:
        if name == "wainjectbench" and MODES[mode]:
            row.status[name] = {"status": "n/a"}
        elif name not in done:
            row.status[name] = {"status": baseline.deferred or "not run"}
        else:
            expected = row.identity | {"command": "final" if world.unlock else "evaluate", "portion": world.portion,
                                       "subset": False, "thresholds_sha256": row.thresholds_sha256,
                                       "scored_with": row.thresholds["scored_with"],
                                       "split_sha256": world.split_sha256}
            if pinned := _manifest_sha256(world, name):
                expected["set_manifest_sha256"] = pinned
            row.status[name], row.found[name] = _read_run(world, folders[name], name, expected, row.t)
    return row


def open_split(root: Path, portion: str) -> Scored:
    """The portion's split file as committed, without any row. For final, only after the unlock."""
    pt.check_guard_files(root)
    data = {p: fg._at_head(root, f"configs/splits/{f}") for p, f in (("dev", DEV_FILE), ("final", FINAL_FILE))}
    splits = dict(zip(("dev", "final"), parse_splits(data["dev"], data["final"]), strict=True))
    unlock = None
    if portion == "final":
        unlock = fg.read_unlock(root)
        if pt._sha(data["final"]) != unlock["final_split_sha256"]:
            raise ManifestError("the final split file is not the unlocked one")
    capture = fg.check_capture(parse_json(fg._at_head(root, fg.CAPTURE), fg.CAPTURE), splits["final"])
    return Scored(root, portion, splits[portion], pt._sha(data[portion]), capture, unlock, [])


def read(root: Path, portion: str) -> Scored:
    if not baselines.REGISTRY:
        raise ManifestError("no baseline is registered, so there is nothing to summarise")
    world = open_split(root, portion)
    known = [(b, m) for b in baselines.REGISTRY.values() for m in MODES if m in b.modes]
    if world.unlock:
        listed = {(r["baseline"], r["input_mode"]) for r in world.unlock["rows"]}
        if gone := sorted(listed - {(b.name, m) for b, m in known}):
            raise ManifestError(f"{fg.UNLOCK} lists rows that are not registered: {gone}")
        if len(listed) != len(world.unlock["rows"]):
            raise ManifestError(f"{fg.UNLOCK} lists a baseline and mode twice")
        known = [(b, m) for b, m in known if (b.name, m) in listed]
    world.rows.extend(_read_row(world, b, m) for b, m in known)
    return world
