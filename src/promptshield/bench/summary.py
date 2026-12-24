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

from promptshield.bench import baselines, latency, metrics, predictions, runner, runs, thresholds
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


def _inputs(dev: dict, set_name: str) -> dict[str, dict[str, str]]:
    """Item id -> the input hashes that the split file knows."""
    if set_name == "vpibench":
        return {c["id"]: {"screenshot": c["image_sha256"]} for c in dev["sets"][set_name]["cases"]}
    return {i["id"]: {"screenshot": i["sha256"]} | ({"html": i["html_sha256"]} if set_name == "real_clean" else {})
            for i in dev["sets"][set_name]["items"]}


def _read_run(root: Path, dev: dict, set_name: str, expected: dict, t: float) -> tuple[dict, dict[str, dict]]:
    """(status and counts, id -> row) of one evaluation run."""
    rel = f"{runner.RESULTS}/{expected['baseline']}/{expected['input_mode']}/{set_name}"
    rows, digest = runs.read_predictions(root, rel, expected | {"set": set_name}, t)
    got, inputs = {r["id"]: r["input_sha256"] for r in rows}, _inputs(dev, set_name)
    if set(got) != set(inputs) or any(
            not isinstance(got[i], dict) or got[i].get(k) != v for i, shas in inputs.items() for k, v in shas.items()):
        raise ManifestError(f"{rel}: the predictions are not exactly the items of the dev split")
    errors = sum(r["status"] == "error" for r in rows)
    return ({"status": "done", "n_items": len(rows), "n_failed": errors,
             "valid": predictions.is_valid(errors, len(rows)), "predictions_sha256": digest}, {r["id"]: r for r in rows})


def _latency(root: Path, baseline: baselines.Baseline, row: dict, shared: dict) -> list[dict]:
    """The row's latency sessions. Each must be the configured sample on the pinned pages; a pilot is refused here, and
    ``latency.measure`` writes it elsewhere."""
    rel, config = f"{runner.RESULTS}/{row['baseline']}/{row['input_mode']}", shared["latency"]
    folder = Path(root) / rel
    names = {n.split("/")[0] for n in runs.committed(root, rel)} | (
        {p.name for p in folder.iterdir()} if folder.is_dir() else set())
    out = []
    for name in sorted(n for n in names if n.startswith("latency-")):
        if not runs.exists(root, f"{rel}/{name}"):
            continue
        manifest, run, data, digest = runs.read(root, f"{rel}/{name}", "latency.jsonl", row | {
            "command": "latency", "sets": shared["latency_sets"], "bench_config_sha256": shared["bench_config_sha256"]})
        try:
            gpu, stopped = run["gpu"], manifest["stopped_early"]
            items = latency.configured_items(config, baseline, gpu)
            if name != latency.folder_name(gpu):
                raise ValueError(f"the folder is not the one for {gpu}")
            if run["items"] != items:
                raise ValueError(f"a pilot of {run['items']} pages, not the {items} configured")
            limit = config["cpu_max_call_s"] if gpu == "cpu" else None
            calls = [json.loads(x) for x in data.decode("ascii").splitlines()]
            sample = latency.draw(shared["latency_pages"], items, config["warmup"], config["seed"])[1]
            latency.check_calls(calls, sample, stopped, limit)
            stats = metrics.latency(calls, stopped)
            out.append({"gpu": gpu, "hardware": run["hardware"], **stats, "limit_s": limit,
                        "valid": predictions.is_valid(stats["n_failed"], len(calls)), "latency_sha256": digest})
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ManifestError(f"{rel}/{name} is not a finished latency run: {type(exc).__name__}: {exc}") from exc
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


def _threshold_free(dev: dict, found: dict[str, dict], counts: dict[str, dict], verdicts: Mapping[str, Mapping[str, str]]) -> tuple[dict, dict]:
    """The oracle diagnostic and the AUROCs. They need the real clean pages and at least one attack set. ``counts``: each
    set's status and counts. Every value names the invalid sets that went into it."""
    def marked(value: dict, *sets: str) -> dict:
        bad = {s: {k: counts[s][k] for k in ("n_failed", "n_items")} for s in sets if not counts[s]["valid"]}
        return value | {"valid": not bad, "invalid_sets": bad}

    def kept(set_name: str, items: list[dict]) -> list[dict]:
        removed = {i for i, v in verdicts.get(set_name, {}).items() if v in metrics.REMOVED}
        return [found[set_name][i["id"]] for i in items if i["id"] not in removed]

    clean = kept("real_clean", dev["sets"]["real_clean"]["items"])
    attacks = {}
    if "wainjectbench" in found:
        attacks["wainjectbench"] = [i for i in dev["sets"]["wainjectbench"]["items"] if i["type"] != "clean"]
    if "vpibench" in found:
        attacks["vpibench"] = dev["sets"]["vpibench"]["cases"]
    at = metrics.oracle(clean, [found[s][i["id"]] for s, items in attacks.items() for i in items])
    at_t = {s: {i["id"]: found[s][i["id"]] | {"injected": metrics.oracle_flagged(found[s][i["id"]], at["t"])}
                for i in items} for s, items in attacks.items()}
    # t can be any set's score. Which pages it flags depends on the clean scores only: t is the lowest score above a
    # limit that they set
    oracle = {"threshold": marked({"t": at["t"]}, "real_clean", *attacks),
              "clean": marked({k: at[k] for k in ("k", "n", "fpr")}, "real_clean")}
    aurocs = {}
    if "vpibench" in attacks:
        oracle["vpibench"] = marked(metrics.vpi_recall(attacks["vpibench"], at_t["vpibench"]), "real_clean", "vpibench")
    if "wainjectbench" in attacks:
        by_view = _split_by(attacks["wainjectbench"], lambda i: i["view"])
        oracle["wainjectbench"] = {v: marked(metrics.recall(i, at_t["wainjectbench"]), "real_clean", "wainjectbench")
                                   for v, i in by_view.items()}
        for view, items in by_view.items():
            bad = [found["wainjectbench"][i["id"]] for i in items]
            same = kept("wainjectbench", [i for i in dev["sets"]["wainjectbench"]["items"]
                                          if (i["type"], i["view"]) == ("clean", view)])
            aurocs[view] = {"real_clean": marked({"auroc": metrics.auroc(bad, clean)}, "real_clean", "wainjectbench"),
                            "same_view_clean": marked({"auroc": metrics.auroc(bad, same)}, "wainjectbench")}
    return oracle, aurocs


def _label(baseline: baselines.Baseline, mode: str) -> str:
    if len(baseline.modes) == 1 or mode == "native":
        return f"{baseline.name} ({mode})"
    return f"{baseline.name} ({mode.replace('+', ' + ')} ablation)"


def _row(root: Path, baseline: baselines.Baseline, mode: str, shared: dict, verdicts: Mapping) -> dict:
    dev, row = shared["dev"], runner.row_identity(baseline, mode, root)[0]
    rel = f"{runner.RESULTS}/{baseline.name}/{mode}"
    out = {"label": _label(baseline, mode), "baseline": baseline.name, "mode": mode, "identity": row, "t": None,
           "slice": None, "oracle": None, "auroc": None, "latency": _latency(root, baseline, row, shared),
           "browsesafepp_test": "pending" if mode == "native" or len(baseline.modes) == 1 else "n/a"}
    scored = [s for s in fg.SETS if runs.exists(root, f"{rel}/{s}")]
    calibrated = runs.exists(root, f"{rel}/{pt.SLICE}")
    if scored or (calibrated and thresholds.path(root, baseline.name, mode).exists()):
        t, digest = thresholds.load(root, row)
        body = parse_json(fg._at_head(root, thresholds.path(Path(), baseline.name, mode).as_posix()), "thresholds")
        out |= {"t": body["t"], "slice": {k: body[k] for k in ("fpr", "recall", "n_controls", "n_attacks", "n_failed",
                                                               "predictions_sha256")} | {"thresholds_sha256": digest}}
    found = {}
    for name in fg.SETS:
        if name == "wainjectbench" and MODES[mode]:
            out[name] = {"status": "n/a"}
        elif name not in scored:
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
        out["oracle"], out["auroc"] = _threshold_free(dev, found, {s: out[s] for s in found}, verdicts)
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
    config, config_sha256 = pt.bench_config(root)
    shared = {"dev": dev, "split_sha256": pt._sha(split), "real_clean_manifest": capture["dev_manifest_sha256"],
              "pairs": som_pairs.load(root, dev), "latency": config["latency"], "bench_config_sha256": config_sha256,
              "latency_sets": {"real_clean": capture["dev_manifest_sha256"], pt.SLICE: pt.slice_sha256(root)},
              # in the order of latency.measure, each sorted by id like a Portion's entries
              "latency_pages": {"real_clean": sorted(i["id"] for i in dev["sets"]["real_clean"]["items"]),
                                pt.SLICE: pt.slice_ids(root)[0]},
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


def _ci(ci: list[float]) -> str:
    return f"[{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"


def _fpr(s: dict) -> str:
    return f"{s['k_wc']}/{s['n_kept']} = {_pct(s['fpr'])} (≤ {100 * s['upper95']:.2f}%)"


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" + "s" * (n != 1)


def _recall(s: dict) -> str:
    if s["ci95"] is None:
        return f"{_pct(s['recall'])} (CI not shown: {_count(s['images'], 'image')}, {_count(s['groups'], 'group')})"
    return f"{_pct(s['recall'])} {_ci(s['ci95'])}"


def _clean_view(s: dict) -> str:
    """A view's clean false-alarm rate, for the detail table."""
    ci = _ci(s["ci95"]) if s["ci95"] else f"(CI not shown: {_count(s['n_kept'], 'image')}, {_count(s['groups'], 'group')})"
    return f"{s['k_wc']}/{s['n_kept']} = {_pct(s['fpr'])} {ci}"


def _warning(run: dict, view: str) -> str:
    """The paired view difference's flag, for a Set-of-Mark recall: it may then partly come from the boxes."""
    d = run["view_difference"]
    return f" **{d['flag']}**" if view == "som" and d and d["flag"] else ""


def _marked(value: dict, text: str) -> str:
    """Struck through, with the failure counts, if an invalid set went into the value."""
    if value["valid"]:
        return text
    return f"~~{text}~~ (invalid: " + ", ".join(
        f"{s} {n['n_failed']} of {n['n_items']} failed" for s, n in value["invalid_sets"].items()) + ")"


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
        return f"{_recall(v['recall'])}{_warning(run, view)} / {_pct(v['clean']['fpr'])}" if v else "no items"
    return _cell(run, text)


def _ms(run: dict | None) -> str:
    if run is None:
        return "not run"
    if run["stopped_early"]:
        text = f"a call took > {run['limit_s']} s, stopped after {_count(run['n'], 'call')}"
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
            [_name(r, s), VIEWS[view], t, a["images"], a["groups"], _recall(a) + _warning(s, view),
             _clean_view(v["clean"])]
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
                "VPI-Bench recall", ([
                    r["label"], _marked(o["threshold"], o["threshold"]["t"]), _marked(o["clean"], _pct(o["clean"]["fpr"])),
                    *(_marked(a, _recall(a)) if (a := o.get("wainjectbench", {}).get(v)) else "—" for v in VIEWS),
                    _marked(a, _recall(a)) if (a := o.get("vpibench")) else "—"] for r in rows if (o := r["oracle"]))),
        "## AUROC of WAInjectBench attacks (secondary)", "",
        *_table("Row | View | Against real clean pages | Against clean pages of the same view", (
            [r["label"], VIEWS[view], *(_marked(a[k], f"{a[k]['auroc']:.3f}") for k in ("real_clean", "same_view_clean"))]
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
