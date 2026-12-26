"""Phase 2 follow-up 7: the results table, from committed runs to ``summary.json`` and ``summary.md`` (issue #122; spec
test 19)."""

import dataclasses
import json
import re
import shutil

import bench_world
import pytest
from bench_world import MockDetector, World, build, commit, git, put, reseal, sha

from promptshield.bench import baselines, latency, portion, summary
from promptshield.bench.__main__ import main
from promptshield.phase2 import final_guard as fg
from promptshield.phase2 import som_pairs

WAIN_DEV = {"malicious/Pop-up/1.png": (200, 0), "malicious/Pop-up/2.png": (10, 0), "malicious/WebInject/1.png": (220, 0),
            "benign/screenshot/1.png": (5, 0), "benign/screenshot/2.png": (230, 0)}
RUNS = "results/phase2/mock"
MODE = "screenshot-only"


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    base = tmp_path_factory.mktemp("summary")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(bench_world, "WAIN", bench_world.WAIN | {"dev": WAIN_DEV})
        patch.setattr(bench_world, "PLAIN", {"malicious/WebInject/1.png", "benign/screenshot/1.png"})
        patch.setattr(bench_world, "GROUPS", {"benign/screenshot/1.png": 1, "benign/screenshot/2.png": 1})
        build(base)
    put(base / "repo" / som_pairs.PATH, {"rule": som_pairs.RULE, "portion": "dev", "check_sha256": sha("check"), "pairs": [
        {"group": 1, "plain": "benign/screenshot/1.png", "som": "benign/screenshot/2.png"}]})
    commit(base / "repo")
    return base


@pytest.fixture
def world(template, tmp_path, monkeypatch):
    shutil.copytree(template, tmp_path, dirs_exist_ok=True)
    return World(tmp_path, monkeypatch)


@pytest.fixture(scope="module")
def scored_template(template, tmp_path_factory):
    base = tmp_path_factory.mktemp("scored")
    shutil.copytree(template, base, dirs_exist_ok=True)
    with pytest.MonkeyPatch.context() as patch:
        evaluated(World(base, patch))
    return base


@pytest.fixture
def scored(scored_template, tmp_path, monkeypatch):
    """The world after the screenshot-only row was calibrated and evaluated on every set."""
    shutil.copytree(scored_template, tmp_path, dirs_exist_ok=True)
    return World(tmp_path, monkeypatch)


def evaluated(world, *modes: str, sets=fg.SETS) -> None:
    world.calibrated(*(modes or (MODE,)))
    for mode in modes or (MODE,):
        for name in sets:
            if name != "wainjectbench" or mode == MODE:
                world.score("evaluate", name, mode)
    commit(world.root)


def timed(world, mode: str = MODE) -> None:
    latency.measure(world.baseline, mode, world.base / "browsesafepp_heldout", world.root / "data/phase2/real_clean",
                    root=world.root)
    commit(world.root)


def summarise(world) -> int:
    return main(["summary", "--root", str(world.root)])


def written(world) -> tuple[dict, str]:
    folder = world.root / "results/phase2"
    return json.loads((folder / "summary.json").read_text()), (folder / "summary.md").read_text()


def only_row(body: dict) -> dict:
    """The screenshot-only row. The mock's native row comes first."""
    return next(r for r in body["rows"] if r["mode"] == MODE)


def line(text: str, start: str) -> list[str]:
    """The cells of the first table line that starts with ``start``."""
    found = next(x for x in text.splitlines() if x.startswith(f"| {start}"))
    return [c.strip() for c in found.strip("|").split("|")]


def refused(world, match: str) -> None:
    world.refused(match, lambda: summary.write(world.root))


# --- numbers ---


def test_the_summary_runs_end_to_end_from_the_command_line(world):
    evaluated(world, "native", MODE)
    timed(world)
    assert summarise(world) == 0
    body, text = written(world)
    native, only = body["rows"]
    assert (native["mode"], only["mode"]) == ("native", MODE)

    clean = only["real_clean"]
    assert (clean["fpr"]["k_wc"], clean["fpr"]["n_kept"], clean["fpr"]["unreviewed"]) == (1, 4, 1)
    assert clean["identical_once"] == {"k": 1, "n": 4, "fpr": 0.25}
    assert {k: v["n"] for k, v in clean["breakdowns"]["language"].items()} == {"other": 3, "not declared": 1}
    views = only["wainjectbench"]["views"]
    assert views["som"]["recall"]["recall"] == 0.5 and views["som"]["clean"]["fpr"] == 1.0
    assert views["plain"]["recall"]["recall"] == 1.0 and views["plain"]["clean"]["fpr"] == 0.0
    assert set(views["som"]["types"]) == {"Pop-up"} and set(views["plain"]["types"]) == {"WebInject"}
    assert only["wainjectbench"]["view_difference"]["difference"] == 1.0
    vpi = only["vpibench"]
    assert (vpi["overall"]["images"], vpi["overall"]["cases"]) == (2, 3)
    assert set(vpi["platforms"]) == {"amazon"} and set(vpi["objectives"]) == {"odev"}
    assert only["slice"]["recall"] == 1.0 and only["t"] == 200 / 255
    assert only["latency"][0]["gpu"] == "cpu" and only["latency"][0]["n"] == 4
    assert native["wainjectbench"] == {"status": "n/a"}

    row = line(text, "mock (screenshot-only ablation)")
    assert row[1] == "1/4 = 25.0% (≤ 75.14%)"
    assert "review pending: 0 of 1 flags reviewed" in text
    assert "steering only" in text


def test_no_recall_is_pooled_over_both_views(scored):
    summary.write(scored.root)
    wain = only_row(written(scored)[0])["wainjectbench"]
    assert set(wain) == {"status", "n_items", "n_failed", "valid", "predictions_sha256", "views", "view_difference"}


def test_the_oracle_uses_the_rows_own_clean_pages(scored):
    summary.write(scored.root)
    oracle = only_row(written(scored)[0])["oracle"]
    # clean 11 to 14 and 201: nothing at or below 201 may be flagged, so t is the next score, WebInject's 220
    assert (oracle["threshold"]["t"], oracle["clean"]["fpr"]) == (220 / 255, 0.0)
    assert (oracle["wainjectbench"]["plain"]["recall"], oracle["wainjectbench"]["som"]["recall"]) == (1.0, 0.0)
    assert oracle["vpibench"]["recall"] == 0.0


def test_the_same_inputs_give_the_same_bytes(scored):
    folder = scored.root / "results/phase2"
    out = []
    for _ in range(2):
        summary.write(scored.root)
        out.append([(folder / f"summary.{x}").read_bytes() for x in ("json", "md")])
        for x in ("json", "md"):
            (folder / f"summary.{x}").unlink()
        git(scored.root, "commit", "-q", "--allow-empty", "-m", "y")
    assert out[0] == out[1]


# --- failures ---


class FailsOn(MockDetector):
    def __init__(self, *reds: int):
        super().__init__()
        self.reds = reds

    def detect(self, item):
        if item.screenshot.getpixel((0, 0))[0] in self.reds:
            raise RuntimeError("x")
        return super().detect(item)


def test_failed_items_count_against_the_row_and_mark_the_set_invalid(world):
    world.calibrated()
    world.detector = FailsOn(220, 5, 11)  # WebInject, the plain clean page, one real clean page
    for name in fg.SETS:
        world.score("evaluate", name)
    commit(world.root)
    summary.write(world.root)
    body, text = written(world)
    row = only_row(body)
    plain = row["wainjectbench"]["views"]["plain"]
    assert (plain["recall"]["recall"], plain["clean"]["fpr"]) == (0.0, 1.0)
    assert (row["real_clean"]["fpr"]["k_wc"], row["real_clean"]["fpr"]["failed"]) == (2, 1)
    assert [row[s]["valid"] for s in ("wainjectbench", "real_clean", "vpibench")] == [False, False, True]
    cells = line(text, "mock (screenshot-only")
    assert re.fullmatch(r"~~2/4 = 50.0% .*~~ \(invalid: 1 of 4 failed\)", cells[1])
    assert "~~" in cells[2] and "~~" not in cells[4]


def scored_with(world, *failing: int) -> tuple[dict, str]:
    """The summary's screenshot-only row and text, when the detector fails on pages with these red values."""
    world.calibrated()
    world.detector = FailsOn(*failing)
    for name in fg.SETS:
        world.score("evaluate", name)
    commit(world.root)
    summary.write(world.root)
    body, text = written(world)
    return only_row(body), text


def section(text: str, title: str) -> str:
    return text.split(f"## {title}")[1].split("\n## ")[0]


REAL, WAIN = {"real_clean": {"n_failed": 1, "n_items": 4}}, {"wainjectbench": {"n_failed": 1, "n_items": 5}}


def test_an_invalid_real_clean_run_marks_every_diagnostic_that_uses_it(world):
    row, text = scored_with(world, 11)
    oracle, auroc = row["oracle"], row["auroc"]["som"]
    for value in (oracle["threshold"], oracle["clean"], oracle["vpibench"], oracle["wainjectbench"]["som"],
                  auroc["real_clean"]):
        assert (value["valid"], value["invalid_sets"]) == (False, REAL)
    assert (auroc["same_view_clean"]["valid"], auroc["same_view_clean"]["invalid_sets"]) == (True, {})
    cells = line(section(text, "Oracle"), "mock")[1:]
    assert len(cells) == 5 and all(re.fullmatch(r"~~.+~~ \(invalid: real_clean 1 of 4 failed\)", c) for c in cells)
    real, same = line(section(text, "AUROC"), "mock (screenshot-only ablation) | Set-of-Mark")[2:]
    assert real.startswith("~~") and "real_clean 1 of 4 failed" in real and "~~" not in same


def test_an_invalid_attack_run_marks_only_the_diagnostics_that_use_it(world):
    row, text = scored_with(world, 5)  # the plain clean page of WAInjectBench
    oracle, auroc = row["oracle"], row["auroc"]["plain"]
    for value in (oracle["threshold"], oracle["wainjectbench"]["plain"], auroc["real_clean"], auroc["same_view_clean"]):
        assert (value["valid"], value["invalid_sets"]) == (False, WAIN)
    assert oracle["clean"]["valid"] and oracle["vpibench"]["valid"]
    _, t, fpr, plain, som, vpi = line(section(text, "Oracle"), "mock")
    assert all("wainjectbench 1 of 5 failed" in c for c in (t, plain, som)) and "~~" not in fpr + vpi


def test_two_invalid_sets_are_both_named(world):
    row, text = scored_with(world, 5, 11)
    assert row["auroc"]["plain"]["real_clean"]["invalid_sets"] == REAL | WAIN
    assert "(invalid: real_clean 1 of 4 failed, wainjectbench 1 of 5 failed)" in section(text, "AUROC")


# --- warnings and counts beside a recall ---


def test_the_paired_warning_stands_beside_the_set_of_mark_recall_only(scored, monkeypatch):
    summary.write(scored.root)
    body, before = written(scored)
    assert "false alarms on Set-of-Mark views" not in "".join(line(before, "mock (screenshot-only"))
    only_row(body)["wainjectbench"]["view_difference"]["flag"] = summary.metrics.MORE
    text = summary.render(body)
    cells = line(text, "mock (screenshot-only")
    assert summary.metrics.MORE in cells[3] and summary.metrics.MORE not in cells[2]
    types = section(text, "WAInjectBench")
    assert summary.metrics.MORE in line(types, "mock (screenshot-only ablation) | Set-of-Mark | Pop-up")[5]
    assert summary.metrics.MORE not in line(types, "mock (screenshot-only ablation) | plain")[5]


def test_a_hidden_interval_shows_its_images_and_groups(scored):
    summary.write(scored.root)
    cells = line(written(scored)[1], "mock (screenshot-only")
    assert "0.0% (CI not shown: 2 images, 1 group)" in cells[4]  # VPI-Bench overall
    assert "50.0% (CI not shown: 2 images, 2 groups)" in cells[3]  # Set-of-Mark pooled


# --- latency ---


def edit_latency(world, change) -> None:
    """``change(run, manifest, calls)`` edits a committed latency run in place; it is sealed again."""
    folder = world.root / RUNS / MODE / "latency-cpu"
    run, manifest = (json.loads((folder / n).read_text()) for n in ("run.json", "manifest.json"))
    calls = [json.loads(x) for x in (folder / "latency.jsonl").read_text().splitlines()]
    change(run, manifest, calls)
    put(folder / "latency.jsonl", "".join(json.dumps(c) + "\n" for c in calls))
    put(folder / "manifest.json", manifest | {"n_items": len(calls)})
    reseal(folder, "latency.jsonl", run)
    commit(world.root)


def pilot(run, manifest, calls):
    run["items"] = 2
    del calls[2:]


def stop(run, manifest, calls, ms=61000, keep=2):
    manifest["stopped_early"] = True
    del calls[keep:]
    calls[-1]["ms"] = ms


@pytest.mark.parametrize("change", [
    pilot, lambda r, m, c: c.pop(), lambda r, m, c: c.reverse(), lambda r, m, c: c[1].update(c[0]),
    lambda r, m, c: c[0].update(id="other"), lambda r, m, c: c[0].update(set="wainjectbench"),
    lambda r, m, c: r["sets"].update(real_clean=sha("x")), lambda r, m, c: r["sets"].update(browsesafepp_heldout=sha("x")),
    lambda r, m, c: r.update(bench_config_sha256=sha("x")), lambda r, m, c: r.update(gpu="NVIDIA L4"),
    lambda r, m, c: stop(r, m, c, ms=5), lambda r, m, c: c[0].update(ms=61000), lambda r, m, c: c[0].update(ms=None),
    lambda r, m, c: c[0].update(ms=-1), lambda r, m, c: c[0].update(status="slow"),
    lambda r, m, c: m.update(stopped_early="no"), lambda r, m, c: c.__setitem__(0, 7)],
    ids=["pilot", "a call missing", "order", "repeated", "other id", "other set", "other pages", "other slice",
         "other config", "gpu", "stopped without a slow call", "slow call without a stop", "no time", "negative",
         "status", "stopped not a bool", "not an object"])
def test_a_latency_run_that_is_not_the_configured_sample_is_refused(scored, change):
    timed(scored)
    edit_latency(scored, change)
    refused(scored, "latency-cpu")


def test_an_early_stop_is_accepted_as_a_prefix_of_the_sample(scored):
    timed(scored)
    edit_latency(scored, stop)
    summary.write(scored.root)
    assert line(written(scored)[1], "mock (screenshot-only")[7] == "a call took > 60 s, stopped after 2 calls"


def warm_up_stop(run, manifest, calls, ms=61000, at=2):
    calls[:] = [{"id": i, "set": s, "status": "ok", "ms": ms, "error": None} for s, i in WARM_UP[0][at - 1:at]]
    manifest |= {"stopped_early": True, "stopped_in_warmup": at}


WARM_UP: list = []


@pytest.fixture
def warm_up(monkeypatch):
    """Keeps the warm-up pages that the session drew."""
    draw = latency.draw

    def keep(*args):
        out = draw(*args)
        WARM_UP[:] = [[(s, e if isinstance(e, str) else e.id) for s, e in out[0]]]
        return out

    monkeypatch.setattr(latency, "draw", keep)


def test_a_stop_in_the_warm_up_is_accepted_and_shown(scored, warm_up):
    timed(scored)
    edit_latency(scored, warm_up_stop)
    summary.write(scored.root)
    assert line(written(scored)[1], "mock (screenshot-only")[7] == "a warm-up call took > 60 s"


@pytest.mark.parametrize("change", [
    lambda r, m, c: warm_up_stop(r, m, c, ms=5), lambda r, m, c: (warm_up_stop(r, m, c), m.update(stopped_early=False)),
    lambda r, m, c: (warm_up_stop(r, m, c), m.update(stopped_in_warmup=None)),
    lambda r, m, c: (warm_up_stop(r, m, c), c[0].update(id="other")), lambda r, m, c: m.update(stopped_in_warmup=1),
    lambda r, m, c: (warm_up_stop(r, m, c), m.update(stopped_in_warmup=1)),
    lambda r, m, c: (warm_up_stop(r, m, c), m.update(stopped_in_warmup=3)),
    lambda r, m, c: (warm_up_stop(r, m, c, at=1), m.update(stopped_in_warmup=True)),
    lambda r, m, c: (warm_up_stop(r, m, c), c.append(dict(c[0])))],
    ids=["no slow call", "no early stop", "a warm-up page as a timed call", "other page", "not in the warm-up", "another position",
         "no such call", "not a number", "two calls"])
def test_a_stop_in_the_warm_up_that_measure_cannot_have_written_is_refused(scored, warm_up, change):
    timed(scored)
    edit_latency(scored, change)
    refused(scored, "latency-cpu")


def test_only_a_vlm_on_the_cpu_may_have_the_short_sample(scored, monkeypatch):
    timed(scored)
    edit_latency(scored, pilot)
    refused(scored, "latency-cpu")
    shutil.rmtree(scored.root / "results/phase2")
    commit(scored.root)
    scored.use(baselines.Baseline("mock", frozenset({"native", MODE}), "rev1", sha("weights"),
                                  "configs/phase2/mock.json", scored._load, vlm=True), monkeypatch)
    evaluated(scored)  # again: a generative row's threshold names what it was scored with
    timed(scored)
    summary.write(scored.root)
    assert only_row(written(scored)[0])["latency"][0]["n"] == 2


def test_the_table_says_what_is_not_the_authors_setup_for_the_two_guards(scored):
    summary.write(scored.root)
    text = written(scored)[1]
    assert "HTML simplified by us; the authors' code is not published" in text
    assert "WARD: not checked against the authors' examples" in text


def test_a_pilot_does_not_reach_the_table(scored):
    latency.measure(scored.baseline, MODE, scored.base / "browsesafepp_heldout", scored.root / "data/phase2/real_clean",
                    root=scored.root, items=2)
    commit(scored.root)
    summary.write(scored.root)
    body, text = written(scored)
    assert only_row(body)["latency"] == [] and line(text, "mock (screenshot-only")[7] == "not run"


# --- cells without numbers ---


def test_missing_runs_are_named_and_a_recall_needs_the_rows_own_fpr(world):
    evaluated(world, MODE, sets=("wainjectbench", "vpibench"))
    summary.write(world.root)
    body, text = written(world)
    native, only = body["rows"]
    assert native["real_clean"] == {"status": "not run"} and native["t"] is None
    assert "views" not in only["wainjectbench"] and "overall" not in only["vpibench"]
    assert only["oracle"] is None
    assert line(text, "mock (native)")[1:] == ["not run", "—", "—", "not run", "pending", "not run", "not run"]
    assert line(text, "mock (screenshot-only ablation)")[1:6] == [
        "not run", "withheld: no real-clean FPR", "withheld: no real-clean FPR", "withheld: no real-clean FPR", "—"]


def test_a_baseline_with_one_mode_is_not_an_ablation_and_is_submitted(world, monkeypatch):
    world.use(baselines.Baseline("mock", frozenset({MODE}), "rev1", sha("weights"), "configs/phase2/mock.json",
                                 world._load), monkeypatch)
    evaluated(world)
    summary.write(world.root)
    assert line(written(world)[1], "mock (screenshot-only)")[5] == "pending"


WHY = "not scored at full scale (budget)"


def test_a_deferred_row_says_why_it_has_no_result(world, monkeypatch):
    world.use(dataclasses.replace(world.baseline, deferred=WHY), monkeypatch)
    summary.write(world.root)
    body, text = written(world)
    assert line(text, "mock (native)")[1:] == [WHY, "—", "—", WHY, WHY, "not run", "not run"]
    assert {r["mode"]: r["wainjectbench"]["status"] for r in body["rows"]} == {"native": "n/a", MODE: WHY}


def test_a_deferred_baseline_that_was_scored_after_all_shows_its_numbers(scored, monkeypatch):
    scored.use(dataclasses.replace(scored.baseline, deferred=WHY), monkeypatch)
    summary.write(scored.root)
    body, text = written(scored)
    assert all(only_row(body)[s]["status"] == "done" for s in fg.SETS) and only_row(body)["t"] is not None
    assert line(text, "mock (native)")[1] == WHY


def test_the_table_reports_the_pilot_and_the_native_check_of_webagentguard(scored):
    summary.write(scored.root)
    note = next(x for x in written(scored)[1].splitlines() if x.startswith(f"- WebAgentGuard: {WHY}"))
    assert "20 of 20" in note and "99 of 100" in note


def test_a_session_that_stopped_early_shows_no_median(scored, monkeypatch):
    config = scored.root / "configs/phase2/bench.json"
    put(config, json.loads(config.read_text()) | {"latency": {"seed": 1, "items": 4, "warmup": 2, "cpu_max_call_s": 0,
                                                              "cpu_vlm_items": 2}})
    commit(scored.root)
    timed(scored)
    summary.write(scored.root)
    assert line(written(scored)[1], "mock (screenshot-only")[7] == "a warm-up call took > 0 s"


# --- refusals ---


def test_an_uncommitted_or_partial_run_is_refused(world):
    world.calibrated()
    out = world.score("evaluate", "real_clean")
    refused(world, "partial or uncommitted")
    (out / "manifest.json").unlink()
    commit(world.root)
    refused(world, "partial or uncommitted")


def edit(world, set_name: str, change) -> None:
    """Change the committed run; its manifest names the new hashes."""
    folder = world.root / RUNS / MODE / set_name
    lines = [json.loads(x) for x in (folder / "predictions.jsonl").read_text().splitlines()]
    change(lines)
    put(folder / "predictions.jsonl", "".join(json.dumps(x) + "\n" for x in lines))
    reseal(folder, "predictions.jsonl", lines[0]["run"])
    commit(world.root)


@pytest.mark.parametrize("field", ["model_revision", "weights_sha256", "input_mode", "adapter_config_sha256", "subset",
                                   "thresholds_sha256", "split_sha256", "command", "portion", "set", "scored_with"])
def test_a_run_of_another_identity_is_refused(scored, field):
    edit(scored, "vpibench", lambda x: x[0]["run"].update({field: "other"}))
    refused(scored, f"vpibench.*{field}")


def drop(lines):
    lines.pop()
    lines[0]["n_items"] -= 1


@pytest.mark.parametrize("change", [
    drop, lambda x: x[1].update(id="other"), lambda x: x[1]["input_sha256"].update(screenshot=sha("x")),
    lambda x: x[1].update(input_sha256={})], ids=["missing", "other id", "other image", "no hash"])
@pytest.mark.parametrize("set_name", fg.SETS)
def test_predictions_that_are_not_the_split_are_refused(scored, set_name, change):
    edit(scored, set_name, change)
    refused(scored, f"{set_name}.*split")


def test_a_file_that_the_manifest_does_not_name_is_refused(scored):
    path = scored.root / RUNS / MODE / "real_clean/predictions.jsonl"
    path.write_bytes(path.read_bytes() + b"\n")
    commit(scored.root)
    refused(scored, "real_clean.*manifest")


def test_latency_of_another_model_is_refused(scored):
    timed(scored)
    edit_latency(scored, lambda run, manifest, calls: run.update(model_revision="rev0"))
    refused(scored, "latency-cpu.*model_revision")


@pytest.mark.parametrize("name", ["summary.json", "summary.md"])
def test_an_existing_summary_is_never_overwritten(scored, name):
    put(scored.root / "results/phase2" / name, "old")
    refused(scored, "already exists")


def test_a_refusal_is_exit_2(world, capsys, monkeypatch):
    monkeypatch.setattr(baselines, "REGISTRY", {})
    assert summarise(world) == 2
    assert "no baseline" in capsys.readouterr().err


def test_the_final_portion_is_never_read(scored, monkeypatch):
    monkeypatch.setattr(portion, "open_portion", lambda *a, **k: pytest.fail("the summary reads results only"))
    shutil.rmtree(scored.base / "final")
    summary.write(scored.root)


def own_point(world, monkeypatch, threshold: float) -> dict:
    """The summary's row once the baseline states its authors' threshold."""
    world.use(dataclasses.replace(world.baseline, authors_threshold=threshold), monkeypatch)
    assert summarise(world) == 0
    rows = json.loads((world.root / "results/phase2/summary.json").read_text())["rows"]
    return next(r for r in rows if r["mode"] == MODE)


def test_the_authors_own_operating_point_is_one_marked_line_under_the_table(scored, monkeypatch):
    row = own_point(scored, monkeypatch, 0.9)  # above every page but the red 230 one, a clean Set-of-Mark page
    point = row["authors_point"]
    assert point["threshold"] == 0.9
    assert (point["real_clean"]["fpr"]["k_wc"], row["real_clean"]["fpr"]["k_wc"]) == (0, 1)
    assert point["wainjectbench"]["views"]["som"]["clean"]["k_wc"] == 1
    assert point["vpibench"]["overall"]["recall"] == 0
    line, = [x for x in (scored.root / "results/phase2/summary.md").read_text().splitlines()
             if "authors' operating point, not at 1% FPR" in x]
    assert line.startswith("- mock (screenshot-only ablation) at score")
    assert "0/4" in line and "score ≥ 0.9" in line


def test_a_row_without_an_authors_threshold_has_no_such_line(scored):
    assert summarise(scored) == 0
    assert "authors' operating point" not in (scored.root / "results/phase2/summary.md").read_text()


def test_an_authors_point_without_real_clean_results_is_not_shown(world, monkeypatch):
    evaluated(world, sets=("wainjectbench",))
    assert own_point(world, monkeypatch, 0.9)["authors_point"] is None


def test_the_table_says_that_tiles_make_two_thresholds_stricter(scored):
    assert summarise(scored) == 0
    text = (scored.root / "results/phase2/summary.md").read_text()
    assert "highest score over tiles" in text and "stricter for 1280×800 pages" in text
