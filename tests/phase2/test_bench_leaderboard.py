"""Phase 2 follow-up 7b: the BrowseSafe++ predictions file and the recorded results (issue #123; spec test 23)."""

import json

import pytest
from bench_world import commit, put, reseal, sha

from promptshield.bench import baselines, leaderboard, predictions, runner, summary, thresholds
from promptshield.bench.__main__ import main
from promptshield.phase2.manifest import ManifestError, sha256_file

MODE = "native"
RESPONSE = {"f1_valid": 0.8, "accuracy_valid": 0.81, "benign_fpr_valid": 0.123, "precision_valid": 0.82,
            "recall_valid": 0.456, "balanced_accuracy_valid": 0.83, "coverage": 1.0, "attack_recall_all": 0.456}


def finished_run(world, n: int = 5, failed: int = 1, **run) -> object:
    """A finished run on ``n`` test pages, as the runner would write it; the first ``failed`` pages failed."""
    row = runner.row_identity(world.baseline, MODE, world.root)[0]
    t, digest = thresholds.load(world.root, row)
    body = {"command": "evaluate", **row, "set": runner.TEST_SET, "subset": False, "thresholds_sha256": digest, "scored_with": None} | run
    out = runner.output_folder(world.root, "mock", MODE, runner.TEST_SET)
    lines = [{"kind": "header", "run": body, "threshold": t, "n_items": n}]
    for i in range(n):
        base = {"id": f"{i:05x}", "input_sha256": {}, "boxes": None, "tiles": None, "info": None, "size": None if i < failed else [20, 10]}
        lines.append(base | ({"status": "error", "score": None, "injected": None, "error": {"type": "E", "message": ""}}
                             if i < failed else
                             {"status": "ok", "score": float(i % 2), "injected": bool(i % 2), "error": None}))
    put(out / "predictions.jsonl", "".join(predictions.dumps(x) + "\n" for x in lines))
    put(out / "manifest.json", {})
    reseal(out, "predictions.jsonl", body)
    put(world.root / leaderboard.CONFIG, {"n_pages": n, "planned_unlock": None})
    commit(world.root)
    return out


@pytest.fixture
def ready(world):
    world.calibrated(MODE)
    return world


def submit(world, day: str = "2027-01-10"):
    return leaderboard.write_file(world.root, world.baseline, MODE, day)


def record(world, response=RESPONSE, day: str = "2027-01-10"):
    path = put(world.base / "response.json", response)
    return leaderboard.record(world.root, world.baseline, MODE, path, day)


def saved(world) -> dict:
    return json.loads((world.root / "results/phase2/leaderboard/mock__native.json").read_text())


# --- the predictions file ---


def test_one_record_per_page_and_a_failed_page_is_injected(ready):
    out = finished_run(ready)
    path = submit(ready)
    assert path == out / "submission.jsonl"
    got = [json.loads(x) for x in path.read_text().splitlines()]
    assert got == [{"id": f"{i:05x}", "view": "screenshot", "injected": i == 0 or i % 2 == 1} for i in range(5)]
    ready.refused("overwrite", lambda: submit(ready))


@pytest.mark.parametrize("failed,valid", [(91, True), (92, False)])
def test_the_full_test_split(ready, failed, valid):
    out = finished_run(ready, 9175, failed)
    got = [json.loads(x) for x in submit(ready).read_text().splitlines()]
    assert len({r["id"] for r in got}) == len(got) == 9175
    assert all(r["injected"] is True for r in got[:failed]) and all(isinstance(r["injected"], bool) for r in got)
    record(ready)
    body = saved(ready)
    assert (body["n_failed"], body["valid"], body["n_pages"]) == (failed, valid, 9175)
    assert body["submission_sha256"] == sha256_file(out / "submission.jsonl")


def test_the_repo_expects_the_9175_test_pages():
    assert leaderboard.settings_of(json.loads((summary.fg.REPO_ROOT / leaderboard.CONFIG).read_text())) == (9175, None)


def test_the_description_says_what_the_row_reads(ready, capsys):
    finished_run(ready)
    assert main(["leaderboard", "file", "--baseline", "mock", "--mode", MODE, "--submit-on", "2027-01-10", "--root",
                 str(ready.root)]) == 0
    assert "also reads the page's HTML and the task" in capsys.readouterr().err


def test_a_run_with_missing_pages_or_of_another_row_is_refused(ready):
    finished_run(ready)
    put(ready.root / leaderboard.CONFIG, {"n_pages": 6, "planned_unlock": None})
    commit(ready.root)
    ready.refused("5 pages, expected 6", lambda: submit(ready))
    finished_run(ready, thresholds_sha256=sha("x"))
    ready.refused("thresholds_sha256", lambda: submit(ready))
    finished_run(ready, scored_with={"batch_size": 1})
    ready.refused("scored_with", lambda: submit(ready))


def test_a_changed_or_unfinished_run_is_refused(ready):
    out = finished_run(ready)
    data = (out / "predictions.jsonl").read_bytes()
    (out / "predictions.jsonl").write_bytes(data + b"\n")
    ready.refused("manifest", lambda: submit(ready))
    (out / "predictions.jsonl").write_bytes(data)
    (out / "manifest.json").unlink()
    ready.refused("manifest.json", lambda: submit(ready))


def test_an_ablation_is_not_submitted(ready):
    ready.refused("not submitted", lambda: leaderboard.write_file(ready.root, ready.baseline, "screenshot-only", "2027-01-10"))


# --- when ---


@pytest.mark.parametrize("day,ok", [("2027-02-21", True), ("2027-02-22", False), ("2027-02-28", False),
                                    ("2027-03-01", True)])
def test_no_submission_in_the_7_days_before_the_planned_unlock(ready, day, ok):
    finished_run(ready)
    put(ready.root / leaderboard.CONFIG, {"n_pages": 5, "planned_unlock": "2027-03-01"})
    commit(ready.root)
    if ok:
        submit(ready, day)
    else:
        ready.refused("planned unlock", lambda: submit(ready, day))


@pytest.mark.parametrize("day,ok", [("2027-01-16", False), ("2027-01-17", True), ("2027-01-04", False)])
def test_one_submission_per_7_days(ready, day, ok):
    finished_run(ready)
    submit(ready)
    record(ready)
    commit(ready.root)
    (runner.output_folder(ready.root, "mock", MODE, runner.TEST_SET) / "submission.jsonl").unlink()
    if ok:
        submit(ready, day)
    else:
        ready.refused("7 days", lambda: submit(ready, day))


@pytest.mark.parametrize("config", [{"n_pages": 0, "planned_unlock": None}, {"n_pages": 5}, [],
                                    {"n_pages": 5, "planned_unlock": "soon"}], ids=str)
def test_unusable_settings_and_dates_are_refused(ready, config):
    finished_run(ready)
    ready.refused("date", lambda: submit(ready, "10 January"))
    put(ready.root / leaderboard.CONFIG, config)
    commit(ready.root)
    ready.refused("leaderboard.json", lambda: submit(ready))


# --- the result ---


def test_exactly_the_eight_fields_are_stored(ready):
    finished_run(ready)
    submit(ready)
    record(ready, RESPONSE | {"message": "ok"})
    assert saved(ready)["response"] == RESPONSE
    assert (saved(ready)["view"], saved(ready)["submitted"]) == ("screenshot", "2027-01-10")
    ready.refused("overwrite", lambda: record(ready))


@pytest.mark.parametrize("change", [{"coverage": 0.999}, {"recall_valid": None}, {"f1_valid": 81.0}, {"f1_valid": True},
                                    {"f1_valid": "0.8"}, {"f1_valid": -0.1}], ids=str)
def test_an_incomplete_response_is_refused(ready, change):
    finished_run(ready)
    submit(ready)
    path = put(ready.base / "response.json", RESPONSE | change)
    ready.refused(next(iter(change)), lambda: leaderboard.record(ready.root, ready.baseline, MODE, path, "2027-01-10"))


@pytest.mark.parametrize("field", RESPONSE)
def test_a_missing_field_is_refused(ready, field):
    finished_run(ready)
    submit(ready)
    path = put(ready.base / "response.json", {k: v for k, v in RESPONSE.items() if k != field})
    ready.refused(field, lambda: leaderboard.record(ready.root, ready.baseline, MODE, path, "2027-01-10"))


def test_a_result_needs_the_file_that_was_submitted(ready):
    out = finished_run(ready)
    with pytest.raises(ManifestError, match="submission.jsonl"):
        record(ready)
    submit(ready)
    (out / "submission.jsonl").write_text("{}\n")
    with pytest.raises(ManifestError, match="submission.jsonl"):
        record(ready)


# --- in the table ---


@pytest.fixture
def in_table(ready):
    from promptshield.phase2 import som_pairs

    put(ready.root / som_pairs.PATHS["dev"], {"rule": som_pairs.RULE, "portion": "dev", "check_sha256": sha("check"), "pairs": []})
    commit(ready.root)
    return ready


def cell(world) -> tuple[object, str]:
    body = summary.collect(world.root)
    row = next(r for r in body["rows"] if r["mode"] == MODE)
    line = next(x for x in summary.render(body).splitlines() if x.startswith("| mock (native)"))
    return row["browsesafepp_test"], line.split("|")[6].strip()


def recorded(world, n: int, failed: int) -> None:
    finished_run(world, n, failed)
    submit(world)
    record(world)
    commit(world.root)


def test_the_table_shows_a_recorded_result(in_table):
    assert cell(in_table)[1] == "pending"
    recorded(in_table, 200, 1)
    body, text = cell(in_table)
    assert body["response"] == RESPONSE
    assert text == "45.6% / 12.3% (failures submitted as injected: 1 of 200)"


def test_an_invalid_result_is_struck_through(in_table):
    recorded(in_table, 200, 3)
    assert cell(in_table)[1] == "~~45.6% / 12.3%~~ (invalid: 3 of 200 failed, submitted as injected)"


@pytest.mark.parametrize("field,value", [("model_revision", "rev0"), ("thresholds_sha256", sha("x")), ("view", "html"),
                                         ("n_failed", 0.5), ("response", {})])
def test_a_result_of_another_row_is_refused(in_table, field, value):
    recorded(in_table, 200, 1)
    path = in_table.root / "results/phase2/leaderboard/mock__native.json"
    put(path, json.loads(path.read_text()) | {field: value})
    commit(in_table.root)
    in_table.refused("leaderboard/mock__native.json", lambda: summary.write(in_table.root))


def test_an_uncommitted_result_is_refused(in_table):
    finished_run(in_table, 200, 1)
    submit(in_table)
    record(in_table)
    in_table.refused("not committed", lambda: summary.write(in_table.root))


def test_a_baseline_cannot_take_the_folders_name():
    with pytest.raises(ValueError, match="leaderboard"):
        baselines.Baseline("leaderboard", frozenset({MODE}), "r", sha("w"), "c", lambda d, c: None)
