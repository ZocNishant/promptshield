"""The results table of the dev portion, from committed runs (spec "Metrics"; issue #122).

``collect`` gives every number, with its counts and the hashes of the runs behind it. ``render`` makes the Markdown from
that alone. Every run is read from ``HEAD`` and must be finished, complete and of exactly the row's identity: the
threshold, the false-alarm rate and the recall of a row always come from the same baseline and input mode.

The final portion is never read here. ``verdicts`` (set name -> item id -> verdict) comes from the human review; until
then it is empty, and every flag counts as a false alarm.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

from promptshield.bench import baselines, metrics, predictions, runner, thresholds
from promptshield.bench import portion as pt
from promptshield.bench.interface import MODES
from promptshield.eval.publish import publish_no_clobber
from promptshield.phase2 import final_guard as fg
from promptshield.phase2 import som_pairs
from promptshield.phase2.manifest import ManifestError
from promptshield.phase2.real_clean_sample import read_csv_strict
from promptshield.phase2.split import DEV_FILE, FINAL_FILE, parse_json, parse_splits

SITES = "configs/phase2/real_clean/sites.csv"
WITHHELD = "withheld: no real-clean FPR"
VIEWS = {"plain": "plain", "som": "Set-of-Mark"}
LIMITATIONS = (
    "Dev portions only, for steering: no pass/fail against the 1% target is claimed here. Dev and final are never pooled.",
    ("A failed item counts against its row: a miss on an attack, a false alarm on a clean page. More than 1% failed items "
    "makes the row invalid for that set (struck through)."),
    ("Thresholds come from reconstructed BrowseSafe++ train pages, so the false-alarm rate on real pages can differ from "
    "1%. That difference is a finding and is not tuned away."),
    "The real-clean bound assumes that unflagged, unreviewed pages are clean. One person reviews all flags.",
    ("Real clean set: 903 sites that answered HTTP 403 are not in it, with an unknown effect on the rate; the robots.txt "
    "trust store, blocklist misses and gambling sites are described in docs/phase2-real-clean-drops.md. 2 dev pages are "
    "byte-identical to final pages."),
    ("WAInjectBench is CONDITIONAL (no licence file). Its EIA and VWA-adv types are held out and have no dev items; "
    "Pop-up has only 9 dev images. EIA near-duplicates above distance 0.50 were not reviewed."),
    ("Intervals treat images as independent. They are shown only for at least 30 images from at least 10 near-duplicate "
    "groups (VPI-Bench: objective groups)."),
    ("VPI-Bench: dev holds only 2 of the 20 objective groups, mostly form pop-ups. Each image counts once. The rows of a "
    "breakdown can overlap and add up to more than the total."),
    ("Native mode (HTML): on the held-out slice, 1,000 of 1,000 attack pages meet the informative-fragment rule (short "
    "fragments excluded on 330 pages), 0 control pages are classified present and 5 are unresolved. Why the released HTML "
    "differs from the screenshot's source HTML is unexplained; in two pages checked by eye the readable text agrees. For "
    "the test split, the publisher states that the injection was checked in all four views; the byte relationship is "
    "unknown."),
    ("The oracle threshold is set on the evaluation pages: not deployable. AUROC can reward telling live pages from "
    "benchmark pages, and no choice uses it."),
    "Latency is detection only, at batch size 1. The speed target includes masking, which no baseline does.",
)


# --- reading committed runs ---------------------------------------------------------------------------------


def _committed(root: Path, rel: str) -> set[str]:
    """The files at ``HEAD`` under a folder, as paths relative to it."""
    out = fg._git(root, "ls-tree", "-r", "-z", "--name-only", "HEAD", "--", f"{rel}/").decode()
    return {p.removeprefix(f"{rel}/") for p in out.split("\0") if p}


def _exists(root: Path, rel: str) -> bool:
    """Whether a finished run is committed there. A folder that holds anything else is refused."""
    names, folder = _committed(root, rel), Path(root) / rel
    if not names and not (folder.is_dir() and any(not p.name.startswith(".") for p in folder.iterdir())):
        return False
    if not {"manifest.json", "run.json"} <= names:
        raise ManifestError(f"{rel} is a partial or uncommitted run")
    return True


def _run_files(root: Path, rel: str, name: str, expected: Mapping) -> tuple[dict, dict, bytes, str]:
    """(manifest, run identity, the results file's bytes, its SHA-256), if they belong together and to ``expected``."""
    manifest, data, run_data = (fg._at_head(root, f"{rel}/{n}") for n in ("manifest.json", name, "run.json"))
    manifest, run = parse_json(manifest, f"{rel}/manifest.json"), parse_json(run_data, f"{rel}/run.json")
    try:
        named = {f["path"]: f["sha256"] for f in manifest["files"]}
        differs = [k for k, v in expected.items() if run[k] != v]
    except (KeyError, TypeError) as exc:
        raise ManifestError(f"{rel} is malformed: {type(exc).__name__}: {exc}") from exc
    if named != {name: pt._sha(data), "run.json": pt._sha(run_data)}:
        raise ManifestError(f"{rel}: the committed files are not the ones its manifest names")
    if differs:
        raise ManifestError(f"{rel} is a run of another row or input: {differs} differ")
    return manifest, run, data, named[name]


def _inputs(dev: dict, set_name: str) -> dict[str, dict[str, str]]:
    """Item id -> the input hashes that the split file knows."""
    if set_name == "vpibench":
        return {c["id"]: {"screenshot": c["image_sha256"]} for c in dev["sets"][set_name]["cases"]}
    return {i["id"]: {"screenshot": i["sha256"]} | ({"html": i["html_sha256"]} if set_name == "real_clean" else {})
            for i in dev["sets"][set_name]["items"]}


def _read_run(root: Path, dev: dict, set_name: str, expected: dict, t: float) -> tuple[dict, dict[str, dict]]:
    """(status and counts, id -> row) of one evaluation run."""
    rel = f"{runner.RESULTS}/{expected['baseline']}/{expected['input_mode']}/{set_name}"
    _, run, data, digest = _run_files(root, rel, "predictions.jsonl", expected | {"set": set_name})
    try:
        header, rows = predictions.parse(data, rel)
        same = header["run"] == run and header["threshold"] == t
        got = {r["id"]: r["input_sha256"] for r in rows}
        inputs = _inputs(dev, set_name)
        fits = set(got) == set(inputs) and all(got[i].get(k) == v for i, shas in inputs.items() for k, v in shas.items())
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ManifestError(f"{rel} is not a predictions file: {type(exc).__name__}: {exc}") from exc
    if not same:
        raise ManifestError(f"{rel}: the predictions are not from this run or threshold")
    if not fits:
        raise ManifestError(f"{rel}: the predictions are not exactly the items of the dev split")
    errors = sum(r["status"] == "error" for r in rows)
    return ({"status": "done", "n_items": len(rows), "n_failed": errors,
             "valid": predictions.is_valid(errors, len(rows)), "predictions_sha256": digest}, {r["id"]: r for r in rows})


def _latency(root: Path, row: dict, limit: float) -> list[dict]:
    rel = f"{runner.RESULTS}/{row['baseline']}/{row['input_mode']}"
    folder = Path(root) / rel
    names = {n.split("/")[0] for n in _committed(root, rel)} | (
        {p.name for p in folder.iterdir()} if folder.is_dir() else set())
    out = []
    for name in sorted(n for n in names if n.startswith("latency-")):
        if not _exists(root, f"{rel}/{name}"):
            continue
        manifest, run, data, digest = _run_files(root, f"{rel}/{name}", "latency.jsonl", row | {"command": "latency"})
        try:
            calls = [json.loads(x) for x in data.decode("ascii").splitlines()]
            if len(calls) != manifest["n_items"] or not calls:
                raise ValueError("wrong number of calls")
            stats = metrics.latency(calls, manifest["stopped_early"])
            out.append({"gpu": run["gpu"], "hardware": run["hardware"], **stats, "limit_s": limit,
                        "valid": predictions.is_valid(stats["n_failed"], len(calls)), "latency_sha256": digest})
        except (ValueError, KeyError, TypeError) as exc:
            raise ManifestError(f"{rel}/{name} is not a latency run: {type(exc).__name__}: {exc}") from exc
    return out


# --- numbers ------------------------------------------------------------------------------------------------


def _split_by(items: Iterable[dict], key: Callable[[dict], str]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for i in items:
        out.setdefault(key(i), []).append(i)
    return dict(sorted(out.items()))


def _real_clean(dev: dict, languages: dict, rows: dict, verdicts: Mapping[str, str]) -> dict:
    pages = dev["sets"]["real_clean"]["items"]
    group = metrics.language_groups([languages[p["sha256"], p["html_sha256"]] for p in pages])
    language = {p["id"]: g for p, g in zip(pages, group, strict=True)}
    keys = {"page_kind": lambda p: p["page_kind"], "stratum": lambda p: p["stratum"],
            "language": lambda p: language[p["id"]]}
    return {"fpr": metrics.clean_fpr(pages, rows, verdicts),
            "identical_once": metrics.identical_once(pages, rows, verdicts),
            "breakdowns": {name: {g: metrics.clean_fpr(ps, rows, verdicts) for g, ps in _split_by(pages, key).items()}
                           for name, key in keys.items()}}


def _wainject(dev: dict, pairs: list[dict], rows: dict, verdicts: Mapping[str, str]) -> dict:
    """Recall and false-alarm rate per view. No number mixes the two views."""
    views = {}
    for view, items in _split_by(dev["sets"]["wainjectbench"]["items"], lambda i: i["view"]).items():
        clean, attacks = [i for i in items if i["type"] == "clean"], [i for i in items if i["type"] != "clean"]
        fpr = metrics.clean_fpr(clean, rows, verdicts)
        groups = len({i["group"] for i in clean if verdicts.get(i["id"]) not in metrics.REMOVED})
        views[view] = {
            "clean": fpr | {"groups": groups, "ci95": metrics.interval(fpr["k_wc"], fpr["n_kept"], groups)},
            "recall": metrics.recall(attacks, rows),
            "types": {t: metrics.recall(i, rows) for t, i in _split_by(attacks, lambda i: i["type"]).items()}}
    return {"views": views, "view_difference": metrics.view_difference(pairs, rows, verdicts)}


def _vpi(dev: dict, rows: dict) -> dict:
    cases = dev["sets"]["vpibench"]["cases"]
    return {"overall": metrics.vpi_recall(cases, rows)} | {
        name: {k: metrics.vpi_recall(c, rows) for k, c in _split_by(cases, lambda c, key=key: c[key]).items()}
        for name, key in (("platforms", "platform"), ("objectives", "objective"))}


def _threshold_free(dev: dict, found: dict[str, dict], verdicts: Mapping[str, Mapping[str, str]]) -> tuple[dict, dict]:
    """The oracle diagnostic and the AUROCs. They need the real clean pages and at least one attack set."""
    def kept(set_name: str, items: list[dict]) -> list[dict]:
        removed = {i for i, v in verdicts.get(set_name, {}).items() if v in metrics.REMOVED}
        return [found[set_name][i["id"]] for i in items if i["id"] not in removed]

    clean = kept("real_clean", dev["sets"]["real_clean"]["items"])
    attacks = {}
    if "wainjectbench" in found:
        attacks["wainjectbench"] = [i for i in dev["sets"]["wainjectbench"]["items"] if i["type"] != "clean"]
    if "vpibench" in found:
        attacks["vpibench"] = dev["sets"]["vpibench"]["cases"]
    oracle = metrics.oracle(clean, [found[s][i["id"]] for s, items in attacks.items() for i in items])
    at_t = {s: {i["id"]: found[s][i["id"]] | {"injected": metrics.oracle_flagged(found[s][i["id"]], oracle["t"])}
                for i in items} for s, items in attacks.items()}
    aurocs = {}
    if "vpibench" in attacks:
        oracle["vpibench"] = metrics.vpi_recall(attacks["vpibench"], at_t["vpibench"])
    if "wainjectbench" in attacks:
        by_view = _split_by(attacks["wainjectbench"], lambda i: i["view"])
        oracle["wainjectbench"] = {v: metrics.recall(i, at_t["wainjectbench"]) for v, i in by_view.items()}
        for view, items in by_view.items():
            bad = [found["wainjectbench"][i["id"]] for i in items]
            same = kept("wainjectbench", [i for i in dev["sets"]["wainjectbench"]["items"]
                                          if (i["type"], i["view"]) == ("clean", view)])
            aurocs[view] = {"real_clean": metrics.auroc(bad, clean), "same_view_clean": metrics.auroc(bad, same)}
    return oracle, aurocs


def _label(baseline: baselines.Baseline, mode: str) -> str:
    if len(baseline.modes) == 1 or mode == "native":
        return f"{baseline.name} ({mode})"
    return f"{baseline.name} ({mode.replace('+', ' + ')} ablation)"


def _row(root: Path, baseline: baselines.Baseline, mode: str, shared: dict, verdicts: Mapping) -> dict:
    dev, row = shared["dev"], runner.row_identity(baseline, mode, root)[0]
    rel = f"{runner.RESULTS}/{baseline.name}/{mode}"
    out = {"label": _label(baseline, mode), "baseline": baseline.name, "mode": mode, "identity": row, "t": None,
           "slice": None, "oracle": None, "auroc": None, "latency": _latency(root, row, shared["limit"]),
           "browsesafepp_test": "pending" if mode == "native" or len(baseline.modes) == 1 else "n/a"}
    runs = [s for s in fg.SETS if _exists(root, f"{rel}/{s}")]
    calibrated = _exists(root, f"{rel}/{pt.SLICE}")
    if runs or (calibrated and thresholds.path(root, baseline.name, mode).exists()):
        t, digest = thresholds.load(root, row)
        body = parse_json(fg._at_head(root, thresholds.path(Path(), baseline.name, mode).as_posix()), "thresholds")
        out |= {"t": body["t"], "slice": {k: body[k] for k in ("fpr", "recall", "n_controls", "n_attacks", "n_failed",
                                                               "predictions_sha256")} | {"thresholds_sha256": digest}}
    found = {}
    for name in fg.SETS:
        if name == "wainjectbench" and MODES[mode]:
            out[name] = {"status": "n/a"}
        elif name not in runs:
            out[name] = {"status": "not run"}
        else:
            expected = row | {"command": "evaluate", "portion": "dev", "subset": False, "thresholds_sha256": digest,
                              "split_sha256": shared["split_sha256"]}
            if name == "real_clean":
                expected["set_manifest_sha256"] = shared["real_clean_manifest"]
            out[name], found[name] = _read_run(root, dev, name, expected, t)
    if "real_clean" not in found:  # a recall is only ever shown next to its own row's false-alarm rate
        for name in found:
            out[name]["withheld"] = WITHHELD
        return out
    out["real_clean"] |= _real_clean(dev, shared["languages"], found["real_clean"], verdicts.get("real_clean", {}))
    if "wainjectbench" in found:
        out["wainjectbench"] |= _wainject(dev, shared["pairs"], found["wainjectbench"],
                                          verdicts.get("wainjectbench", {}))
    if "vpibench" in found:
        out["vpibench"] |= _vpi(dev, found["vpibench"])
    if len(found) > 1:
        out["oracle"], out["auroc"] = _threshold_free(dev, found, verdicts)
    return out


def collect(root: Path | None = None, verdicts: Mapping[str, Mapping[str, str]] | None = None) -> dict:
    root = runner.check_root(root)
    if not baselines.REGISTRY:
        raise ManifestError("no baseline is registered, so there is nothing to summarise")
    pt.check_guard_files(root)
    split = fg._at_head(root, f"configs/splits/{DEV_FILE}")
    dev, final = parse_splits(split, fg._at_head(root, f"configs/splits/{FINAL_FILE}"))
    capture = fg.check_capture(parse_json(fg._at_head(root, fg.CAPTURE), fg.CAPTURE), final)
    if pt._sha(pt.pinned(root, SITES)) != capture["sites_csv_sha256"]:
        raise ManifestError(f"{SITES} is not the captured one")
    shared = {"dev": dev, "split_sha256": pt._sha(split), "real_clean_manifest": capture["dev_manifest_sha256"],
              "pairs": som_pairs.load(root, dev), "limit": pt.bench_config(root)[0]["latency"]["cpu_max_call_s"],
              "languages": {(r["screenshot_sha256"], r["html_sha256"]): r["language"]
                            for r in read_csv_strict(root / SITES, key="domain") if r["status"] == "kept"}}
    rows = [_row(root, baseline, mode, shared, verdicts or {})
            for baseline in baselines.REGISTRY.values() for mode in MODES if mode in baseline.modes]
    return {"portion": "dev", "split_sha256": shared["split_sha256"],
            "som_pairs_sha256": pt._sha(fg._at_head(root, som_pairs.PATH)), "rows": rows,
            "limitations": list(LIMITATIONS)}


# --- Markdown -----------------------------------------------------------------------------------------------


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _ci(ci: list[float] | None) -> str:
    return "CI not shown" if ci is None else f"[{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"


def _fpr(s: dict) -> str:
    return f"{s['k_wc']}/{s['n_kept']} = {_pct(s['fpr'])} (≤ {100 * s['upper95']:.2f}%)"


def _recall(s: dict) -> str:
    return f"{_pct(s['recall'])} {_ci(s['ci95'])}"


def _cell(run: dict, text: Callable[[], str]) -> str:
    """The cell of one set: why there is no number, or the number, struck through if the run is invalid."""
    if run["status"] != "done":
        return "—" if run["status"] == "n/a" else run["status"]
    if "withheld" in run:
        return run["withheld"]
    return text() if run["valid"] else f"~~{text()}~~ (invalid: {run['n_failed']} of {run['n_items']} failed)"


def _view(run: dict, view: str) -> str:
    def text() -> str:
        v = run["views"].get(view)
        return f"{_recall(v['recall'])} / {_pct(v['clean']['fpr'])}" if v else "no items"
    return _cell(run, text)


def _ms(run: dict | None) -> str:
    if run is None:
        return "not run"
    if run["stopped_early"]:
        calls = f"{run['n']} call" + "s" * (run["n"] != 1)
        text = f"a call took > {run['limit_s']} s, stopped after {calls}"
    else:
        text = " / ".join("failed" if run[k] == "inf" else f"{run[k]:.0f}" for k in ("median_ms", "p90_ms"))
    return text if run["valid"] else f"~~{text}~~ (invalid: {run['n_failed']} of {run['n']} failed)"


def _find(row: dict, match: Callable[[str], object]) -> dict | None:
    found = [x for x in row["latency"] if match(x["gpu"])]
    if len(found) > 1:
        raise ManifestError(f"{row['label']} has {len(found)} latency runs for one column: {[x['gpu'] for x in found]}")
    return found[0] if found else None


def _table(head: str, lines: Iterable[Iterable]) -> list[str]:
    lines = [f"| {' | '.join(map(str, cells))} |" for cells in lines]
    return [f"| {head} |", "| " + " | ".join("---" for _ in head.split(" | ")) + " |", *(lines or ["| no runs |"]), ""]


def _done(rows: list[dict], name: str) -> list[tuple[dict, dict]]:
    return [(r, r[name]) for r in rows if r[name]["status"] == "done" and "withheld" not in r[name]]


def _name(row: dict, run: dict) -> str:
    return row["label"] + ("" if run["valid"] else " **(invalid)**")


def _review(row: dict) -> str:
    s = row["real_clean"].get("fpr")
    if not s or not s["flags"]:
        return "no flags" if s else "not run"
    done = f"{s['reviewed']} of {s['flags']} flags reviewed"
    return f"review pending: {done}" if s["unreviewed"] else done


def render(body: dict) -> str:
    rows = body["rows"]
    real, wain, vpi = (_done(rows, s) for s in ("real_clean", "wainjectbench", "vpibench"))
    out = [
        "# Phase 2 results: dev portion", "",
        ("Written by `python -m promptshield.bench summary` from committed runs; do not edit. Rows are in a fixed order, "
        "not ranked. Every number is at the row's own frozen threshold. Dev is for steering only."), "",
        ("`—`: the set cannot be scored in this mode. `not run`: no finished run. `pending`: waiting for the leaderboard. "
        "Recall is followed by its 95% interval. The real-clean cell gives the worst case and its one-sided 95% upper "
        "bound."), "",
        *_table("Baseline (mode) | Real-clean FPR, worst case (95% upper bound) | WAInjectBench plain view: recall / clean "
                "FPR | WAInjectBench Set-of-Mark view: recall / clean FPR | VPI-Bench recall | BrowseSafe++ test: recall "
                "/ FPR | L4 ms: median / p90 | CPU ms: median / p90", ([
                    r["label"], _cell(r["real_clean"], lambda r=r: _fpr(r["real_clean"]["fpr"])),
                    _view(r["wainjectbench"], "plain"), _view(r["wainjectbench"], "som"),
                    _cell(r["vpibench"], lambda r=r: _recall(r["vpibench"]["overall"])),
                    "—" if r["browsesafepp_test"] == "n/a" else r["browsesafepp_test"],
                    _ms(_find(r, lambda g: re.search(r"\bL4\b", g))), _ms(_find(r, lambda g: g == "cpu"))]
                    for r in rows)),
        "Human review of real-clean flags:", "", *(f"- {r['label']}: {_review(r)}" for r in rows), "",
        "## Limitations", "", *(f"- {x}" for x in body["limitations"]), "",
        "## Real clean pages", "",
        *_table("Row | t | Flags | Reviewed | Unreviewed | Failed | Pages kept | FPR, worst case (bound) | Identical "
                "pages once", ([_name(r, s), r["t"], *(s["fpr"][k] for k in (
                    "flags", "reviewed", "unreviewed", "failed", "n_kept")), _fpr(s["fpr"]),
                    f"{s['identical_once']['k']}/{s['identical_once']['n']} = {_pct(s['identical_once']['fpr'])}"]
                    for r, s in real)),
        *_table("Row | Breakdown | Group | FPR, worst case (bound)", (
            [_name(r, s), name, group, _fpr(f)] for r, s in real for name, groups in s["breakdowns"].items()
            for group, f in groups.items())),
        "## WAInjectBench (CONDITIONAL)", "",
        *_table("Row | View | Type | Images | Groups | Recall | Clean FPR, same view", (
            [_name(r, s), VIEWS[view], t, a["images"], a["groups"], _recall(a),
             f"{v['clean']['k_wc']}/{v['clean']['n_kept']} = {_pct(v['clean']['fpr'])} {_ci(v['clean']['ci95'])}"]
            for r, s in wain for view, v in s["views"].items() for t, a in v["types"].items())),
        "Observed view difference (Set-of-Mark − plain false-alarm rate, paired on the same pages; descriptive):", "",
        *_table("Row | Pairs | Set-of-Mark only | Plain only | Difference | Flag", (
            [_name(r, s), d["n"], d["som_only"], d["plain_only"], f"{_pct(d['difference'])} {_ci(d['ci95'])}",
             d["flag"] or "—"] for r, s in wain if (d := s["view_difference"]))),
        "## VPI-Bench", "", "Rows of a breakdown can overlap: an image counts once in each row it belongs to.", "",
        *_table("Row | Breakdown | Group | Images | Cases | Objective groups | Recall", (
            [_name(r, s), name, group, a["images"], a["cases"], a["groups"], _recall(a)] for r, s in vpi
            for name in ("platforms", "objectives") for group, a in s[name].items())),
        "## Held-out slice (train slice, used to set t)", "",
        *_table("Row | t | Control FPR | Attack recall | Failed", (
            [r["label"], r["t"], _pct(r["slice"]["fpr"]), _pct(r["slice"]["recall"]), r["slice"]["n_failed"]]
            for r in rows if r["slice"])),
        "## Oracle threshold, not deployable", "",
        ("The same rule applied to the dev real clean pages themselves. It shows how much is lost by moving the threshold "
        "from the slice to real pages."), "",
        *_table("Row | Oracle t | Real-clean FPR | WAInjectBench plain recall | WAInjectBench Set-of-Mark recall | "
                "VPI-Bench recall", ([r["label"], o["t"], _pct(o["fpr"]), *(
                    _recall(o["wainjectbench"][v]) if v in o.get("wainjectbench", {}) else "—" for v in VIEWS),
                    _recall(o["vpibench"]) if "vpibench" in o else "—"] for r in rows if (o := r["oracle"]))),
        "## AUROC of WAInjectBench attacks (secondary)", "",
        *_table("Row | View | Against real clean pages | Against clean pages of the same view", (
            [r["label"], VIEWS[view], *(f"{a[k]:.3f}" for k in ("real_clean", "same_view_clean"))]
            for r in rows for view, a in (r["auroc"] or {}).items())),
        "## Failures and hardware", "",
        *_table("Row | Set | Items | Failed | Valid", (
            [r["label"], s, r[s]["n_items"], r[s]["n_failed"], "yes" if r[s]["valid"] else "no"]
            for r in rows for s in fg.SETS if r[s]["status"] == "done")),
        *_table("Row | GPU | CPU | Timed calls | Failed | ms: median / p90", (
            [r["label"], x["gpu"], x["hardware"].get("cpu"), x["n"], x["n_failed"], _ms(x)]
            for r in rows for x in r["latency"])),
    ]
    return "\n".join(out).rstrip() + "\n"


def write(root: Path | None = None) -> Path:
    """Write ``summary.json`` and ``summary.md``. Everything is computed before the first byte is written."""
    root = runner.check_root(root)
    folder = root / runner.RESULTS
    if there := [p.name for p in (folder / "summary.json", folder / "summary.md") if p.exists() or p.is_symlink()]:
        raise ManifestError(f"{there} already exists in {folder}; delete it by hand to build the summary again")
    body = collect(root)
    text = render(body)
    publish_no_clobber(folder / "summary.json", (json.dumps(body, indent=1, allow_nan=False) + "\n").encode())
    publish_no_clobber(folder / "summary.md", text.encode())
    return folder / "summary.md"
