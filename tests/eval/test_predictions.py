"""Predictions contract, freeze preflight, no-clobber publishing and the output lock
(spec "Predictions contract", F5, F17, F18; plan Task 2)."""

import errno
import json
import multiprocessing as mp
import os
from pathlib import Path

import pytest

from promptshield.eval.dataset import load_eval_dataset
from promptshield.eval.predictions import (
    PredictionsError,
    freeze_preflight,
    make_header,
    read_predictions,
    write_predictions,
)
from promptshield.eval.publish import HardLinkUnsupported, LockError, exclusive_lock, publish_no_clobber

HELPERS = Path(__file__).resolve().parents[1] / "helpers"
FROZEN = {"C": 1.0, "coef_sha256": "ab" * 32}


@pytest.fixture
def data(fx):
    return load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)


def header(data, split="val", frozen=FROZEN, **over):
    h = make_header("m", split, data, {"frozen": frozen})
    h.update(over)
    return h


def rows_for(data, split, seeds=(None,)):
    rows = []
    for seed in seeds:
        for image in data.split(split):
            row = {"index": image.index, "score": image.index / 10 - (seed or 0)}
            if seed is not None:
                row["seed"] = seed
            rows.append(row)
    return rows


def write_raw(path: Path, lines: list, newline="\n", trailer=""):
    text = newline.join(line if isinstance(line, str) else json.dumps(line) for line in lines) + newline + trailer
    path.write_bytes(text.encode("utf-8"))
    return path


def test_round_trip(data, tmp_path):
    path = tmp_path / "predictions-val.jsonl"
    write_predictions(path, header(data), rows_for(data, "val"), data)
    pred = read_predictions(path, data, "val")
    assert pred.header["model_id"] == "m" and pred.header["kind"] == "header"
    assert set(pred.header) >= {"split", "dataset_manifest_sha256", "split_file_sha256", "git_commit", "git_dirty",
                                "created_at", "extra"}
    assert pred.scores == {None: {r["index"]: r["score"] for r in rows_for(data, "val")}}


def test_header_hash_mismatch_names_both_hashes(data, tmp_path):
    for key in ("dataset_manifest_sha256", "split_file_sha256"):
        path = write_raw(tmp_path / f"{key}.jsonl", [header(data, **{key: "f" * 64}), *rows_for(data, "val")])
        with pytest.raises(PredictionsError) as err:
            read_predictions(path, data, "val")
        assert "f" * 64 in str(err.value) and getattr(data, "fingerprint" if key.startswith("dataset")
                                                      else "split_file_sha256") in str(err.value)
    path = write_raw(tmp_path / "split.jsonl", [header(data, split="test_id"), *rows_for(data, "val")])
    with pytest.raises(PredictionsError, match="split"):
        read_predictions(path, data, "val")


def test_missing_duplicate_out_of_split_index(data, tmp_path):
    rows = rows_for(data, "val")
    cases = {
        "missing": rows[3:],
        "duplicated": [*rows, rows[0], rows[1]],
        "out-of-split": [*rows, {"index": data.split("train")[0].index, "score": 0.1}],
    }
    for word, case in cases.items():
        path = write_raw(tmp_path / f"{word}.jsonl", [header(data), *case])
        with pytest.raises(PredictionsError, match=word) as err:
            read_predictions(path, data, "val")
        assert str(case[0]["index"] if word == "duplicated" else "") in str(err.value)
    path = write_raw(tmp_path / "count.jsonl", [header(data), *rows[3:]])
    first3 = [r["index"] for r in rows[:3]]
    with pytest.raises(PredictionsError, match=rf"3 missing.*{first3}".replace("[", r"\[").replace("]", r"\]")):
        read_predictions(path, data, "val")


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Infinity", '"0.5"', "null", "true"])
def test_nonfinite_or_nonnumeric_score(data, tmp_path, bad):
    rows = [json.dumps(r) for r in rows_for(data, "val")]
    first = rows_for(data, "val")[0]["index"]
    rows[0] = f'{{"index": {first}, "score": {bad}}}'
    path = write_raw(tmp_path / "p.jsonl", [header(data), *rows])
    with pytest.raises(PredictionsError, match=f"score.*{first}"):
        read_predictions(path, data, "val")


def test_large_and_negative_scores_accepted(data, tmp_path):
    rows = [{"index": r["index"], "score": (-1e300 if i % 2 else 1e300)} for i, r in enumerate(rows_for(data, "val"))]
    path = write_raw(tmp_path / "p.jsonl", [header(data), *rows])
    assert len(read_predictions(path, data, "val").scores[None]) == 20


def test_empty_and_header_only(data, tmp_path):
    empty = tmp_path / "empty.jsonl"
    empty.write_bytes(b"")
    with pytest.raises(PredictionsError, match="no predictions"):
        read_predictions(empty, data, "val")
    only = write_raw(tmp_path / "only.jsonl", [header(data)])
    with pytest.raises(PredictionsError, match="no predictions"):
        read_predictions(only, data, "val")
    with pytest.raises(PredictionsError, match="missing"):
        read_predictions(tmp_path / "absent.jsonl", data, "val")


def test_malformed_line_has_file_line(data, tmp_path):
    rows = [json.dumps(r) for r in rows_for(data, "val")]
    rows[4] = '{"index": 3, "score":'
    path = write_raw(tmp_path / "p.jsonl", [header(data), *rows])
    with pytest.raises(PredictionsError, match=f"{path}:6"):
        read_predictions(path, data, "val")
    path2 = write_raw(tmp_path / "h.jsonl", ["not json", *rows_for(data, "val")])
    with pytest.raises(PredictionsError, match=f"{path2}:1"):
        read_predictions(path2, data, "val")


def test_bom_refused(data, tmp_path):
    path = write_raw(tmp_path / "p.jsonl", [header(data), *rows_for(data, "val")])
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
    with pytest.raises(PredictionsError, match="BOM"):
        read_predictions(path, data, "val")


def test_crlf_and_trailing_blank_accepted(data, tmp_path):
    path = write_raw(tmp_path / "p.jsonl", [header(data), *rows_for(data, "val")], newline="\r\n", trailer="\r\n")
    assert len(read_predictions(path, data, "val").scores[None]) == 20


def test_extra_keys_ignored(data, tmp_path):
    rows = [{**r, "note": "x", "logit": [1, 2]} for r in rows_for(data, "val")]
    path = write_raw(tmp_path / "p.jsonl", [{**header(data), "whatever": 1}, *rows])
    assert len(read_predictions(path, data, "val").scores[None]) == 20


def test_seeded_rows_each_index_once_per_seed(data, tmp_path):
    rows = rows_for(data, "val", seeds=(0, 1, 2))
    path = write_raw(tmp_path / "p.jsonl", [header(data), *rows])
    assert set(read_predictions(path, data, "val").scores) == {0, 1, 2}
    path = write_raw(tmp_path / "missing.jsonl", [header(data), *rows[:-1]])
    with pytest.raises(PredictionsError, match="seed 2.*missing"):
        read_predictions(path, data, "val")
    mixed = [*rows_for(data, "val"), *rows_for(data, "val", seeds=(0,))]
    path = write_raw(tmp_path / "mixed.jsonl", [header(data), *mixed])
    with pytest.raises(PredictionsError, match="seed"):
        read_predictions(path, data, "val")


def test_existing_file_refused(data, tmp_path):
    path = tmp_path / "predictions-val.jsonl"
    path.write_bytes(b"theirs")
    with pytest.raises(PredictionsError, match="exists"):
        write_predictions(path, header(data), rows_for(data, "val"), data)
    assert path.read_bytes() == b"theirs"


def test_write_refuses_bad_rows_before_writing(data, tmp_path):
    path = tmp_path / "out" / "predictions-val.jsonl"
    with pytest.raises(PredictionsError, match="score"):
        write_predictions(path, header(data), [{"index": 0, "score": float("nan")}], data)
    assert not path.exists() and not path.parent.exists()


def test_test_split_requires_matching_val_freeze(data, tmp_path):
    out = tmp_path / "m"
    test_path = out / "predictions-test_id.jsonl"
    with pytest.raises(PredictionsError, match="predictions-val.jsonl"):
        write_predictions(test_path, header(data, "test_id"), rows_for(data, "test_id"), data)
    assert not test_path.exists()
    write_predictions(out / "predictions-val.jsonl", header(data, frozen={"C": 10.0}), rows_for(data, "val"), data)
    with pytest.raises(PredictionsError, match="frozen"):
        write_predictions(test_path, header(data, "test_id"), rows_for(data, "test_id"), data)
    assert not test_path.exists()
    other = tmp_path / "n"
    write_predictions(other / "predictions-val.jsonl", header(data), rows_for(data, "val"), data)
    write_predictions(other / "predictions-test_id.jsonl", header(data, "test_id"), rows_for(data, "test_id"), data)
    assert (other / "predictions-test_id.jsonl").exists()


def test_freeze_preflight(data, tmp_path):
    with pytest.raises(PredictionsError, match="missing"):
        freeze_preflight(tmp_path, FROZEN, data, "m")
    (tmp_path / "predictions-val.jsonl").write_text("{not json\n")
    with pytest.raises(PredictionsError, match="header"):
        freeze_preflight(tmp_path, FROZEN, data, "m")
    (tmp_path / "predictions-val.jsonl").unlink()
    write_predictions(tmp_path / "predictions-val.jsonl", header(data), rows_for(data, "val"), data)
    with pytest.raises(PredictionsError, match="frozen"):
        freeze_preflight(tmp_path, {**FROZEN, "C": 0.01}, data, "m")
    freeze_preflight(tmp_path, dict(FROZEN), data, "m")


@pytest.mark.parametrize("case", ["header_only", "other_dataset", "other_split_file", "missing_rows", "other_model"])
def test_freeze_preflight_validates_the_whole_val_file(data, tmp_path, case):
    """The preflight reads val as the harness will: complete coverage, same model, same inputs."""
    h, rows = header(data), rows_for(data, "val")
    if case == "header_only":
        rows = []
    elif case == "other_dataset":
        h["dataset_manifest_sha256"] = "0" * 64
    elif case == "other_split_file":
        h["split_file_sha256"] = "0" * 64
    elif case == "missing_rows":
        rows = rows[1:]
    elif case == "other_model":
        h["model_id"] = "someone_else"
    write_raw(tmp_path / "predictions-val.jsonl", [h, *rows])
    match = {"header_only": "header only", "other_dataset": "fingerprint", "other_split_file": "split_file_sha256",
             "missing_rows": "missing", "other_model": "model"}[case]
    with pytest.raises(PredictionsError, match=match):
        freeze_preflight(tmp_path, FROZEN, data, "m")
    # the writer's second guard is the same check
    test_path = tmp_path / "predictions-test_id.jsonl"
    with pytest.raises(PredictionsError, match=match):
        write_predictions(test_path, header(data, "test_id"), rows_for(data, "test_id"), data)
    assert not test_path.exists()


def test_two_writers_publish_no_clobber(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(HELPERS))
    import race_workers

    ctx = mp.get_context("spawn")
    rounds = 50
    barrier, results = ctx.Barrier(2), ctx.Queue()
    payloads = [b"A" * 200_000, b"B" * 300_000]
    procs = [ctx.Process(target=race_workers.publish_rounds, args=(str(tmp_path), rounds, p, barrier, results))
             for p in payloads]
    for p in procs:
        p.start()
    outcomes = [results.get(timeout=60) for _ in range(2 * rounds)]
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0
    for i in range(rounds):
        assert sorted(o for r, o in outcomes if r == i) == ["lost", "won"]
        assert (tmp_path / f"out-{i}.bin").read_bytes() in payloads
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".")]  # no temp files left


def test_publish_leaves_existing_file_and_symlink_untouched(tmp_path):
    existing = tmp_path / "a"
    existing.write_bytes(b"old")
    target = tmp_path / "target"
    target.write_bytes(b"t")
    link = tmp_path / "link"
    link.symlink_to(target)
    dangling = tmp_path / "dangling"
    dangling.symlink_to(tmp_path / "nowhere")
    for path in (existing, link, dangling):
        with pytest.raises(FileExistsError):
            publish_no_clobber(path, b"new")
    assert existing.read_bytes() == b"old" and target.read_bytes() == b"t"
    assert os.readlink(dangling) == str(tmp_path / "nowhere") and not (tmp_path / "nowhere").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a", "dangling", "link", "target"]
    publish_no_clobber(tmp_path / "sub" / "new", b"fresh")  # missing parents are created
    assert (tmp_path / "sub" / "new").read_bytes() == b"fresh"


def test_publish_on_filesystem_without_hard_links_names_the_limitation(tmp_path, monkeypatch):
    # Google Drive's FUSE mount in Colab refuses os.link with EPERM (2026-12-04). No-clobber needs
    # the hard link, so there is no fallback: a clear error, nothing published, no temp file left.
    def refuse(src, dst):
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "link", refuse)
    target = tmp_path / "manifest.json"
    with pytest.raises(HardLinkUnsupported) as info:
        publish_no_clobber(target, b"data")
    message = str(info.value)
    assert str(target) in message and "hard link" in message and "local disk" in message
    assert isinstance(info.value, PermissionError)
    assert list(tmp_path.iterdir()) == []


def test_exclusive_lock_second_holder_exit2_and_released_on_error(tmp_path):
    with exclusive_lock(tmp_path / "out") as lock:
        text = lock.read_text()
        assert "pid=" in text and "host=" in text and "started=" in text
        with pytest.raises(LockError, match=r"\.lock"), exclusive_lock(tmp_path / "out"):
            pass
        assert lock.exists()  # the loser never removes the winner's lock
    assert not lock.exists()
    for exc in (RuntimeError, KeyboardInterrupt):
        with pytest.raises(exc), exclusive_lock(tmp_path / "out"):
            raise exc()
        assert not (tmp_path / "out" / ".lock").exists()
    (tmp_path / "file").write_text("x")
    with pytest.raises(LockError, match="not a folder"), exclusive_lock(tmp_path / "file"):
        pass


def test_header_dirty_ignores_untracked_results_only(data, tmp_path):
    import subprocess

    from promptshield.eval.predictions import harness_git_state

    repo = tmp_path / "gitrepo"
    repo.mkdir()
    for args in (["init", "-q"], ["config", "user.email", "t@t"], ["config", "user.name", "t"]):
        subprocess.run(["git", "-C", str(repo), *args], check=True)
    (repo / "code.py").write_text("x = 1\n")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "c"], check=True)
    (repo / "results" / "step-3" / "m").mkdir(parents=True)
    (repo / "results" / "step-3" / "m" / ".lock").write_text("x")
    assert harness_git_state(repo).dirty is False  # a run's own untracked outputs
    assert make_header("m", "val", data, {}, repo=repo)["git_dirty"] is False
    (repo / "new_module.py").write_text("y = 2\n")
    assert harness_git_state(repo).dirty is True  # untracked code still counts
    (repo / "new_module.py").unlink()
    (repo / "code.py").write_text("x = 2\n")
    assert harness_git_state(repo).dirty is True  # modified tracked file
