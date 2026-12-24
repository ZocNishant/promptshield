"""Phase 2 follow-up 7: the results table, from committed runs to ``summary.json`` and ``summary.md`` (issue #122; spec
test 19)."""

import json
import re
import shutil

import bench_world
import pytest
from bench_world import MockDetector, World, build, commit, git, put, sha

from promptshield.bench import baselines, latency, portion, summary
from promptshield.bench.__main__ import main
from promptshield.phase2 import final_guard as fg
from promptshield.phase2 import som_pairs
from promptshield.phase2.manifest import ManifestError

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
    assert (oracle["t"], oracle["fpr"]) == (220 / 255, 0.0)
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


def test_a_session_that_stopped_early_shows_no_median(scored, monkeypatch):
    config = scored.root / "configs/phase2/bench.json"
    put(config, json.loads(config.read_text()) | {"latency": {"seed": 1, "items": 4, "warmup": 2, "cpu_max_call_s": 0}})
    commit(scored.root)
    timed(scored)
    summary.write(scored.root)
    assert line(written(scored)[1], "mock (screenshot-only")[7] == "a call took > 0 s, stopped after 1 call"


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
    put(folder / "run.json", lines[0]["run"])
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["files"] = [{"path": n, "sha256": sha((folder / n).read_bytes())} for n in ("predictions.jsonl", "run.json")]
    put(folder / "manifest.json", manifest)
    commit(world.root)


@pytest.mark.parametrize("field", ["model_revision", "weights_sha256", "input_mode", "adapter_config_sha256", "subset",
                                   "thresholds_sha256", "split_sha256", "command", "portion", "set"])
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
    folder = scored.root / RUNS / MODE / "latency-cpu"
    run = json.loads((folder / "run.json").read_text()) | {"model_revision": "rev0"}
    put(folder / "run.json", run)
    manifest = json.loads((folder / "manifest.json").read_text())
    for f in manifest["files"]:
        f["sha256"] = sha((folder / f["path"]).read_bytes())
    put(folder / "manifest.json", manifest)
    commit(scored.root)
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


def test_verdicts_reach_every_row(scored):
    dev = json.loads((scored.root / "configs/splits/phase2_dev_v1.json").read_text())["sets"]["real_clean"]["items"]
    flagged = next(i["id"] for i in dev if i["sha256"] == sha(bench_world.clean_page("dev", 201)[0]))
    body = summary.collect(scored.root, {"real_clean": {flagged: "contains-injection"}})
    fpr = only_row(body)["real_clean"]["fpr"]
    assert (fpr["k_wc"], fpr["n_kept"]) == (0, 3)
    with pytest.raises(ManifestError, match="unknown"):
        summary.collect(scored.root, {"real_clean": {"nope": "clean"}})
