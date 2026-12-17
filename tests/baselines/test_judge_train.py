"""Teacher scoring for v2 distillation: pilot, bridge and train modes (spec docs/specs/v2-distillation.md
"Teacher scoring", "Score contracts", "Any-input behaviour", tests 1, 2, 3, 6, 7), with a fake Qwen
judge on the fixture dataset."""

import hashlib
import json
import math
import shutil
from pathlib import Path

import pytest

from promptshield.baselines import judge_train as jt
from promptshield.baselines import qwen_judge as qj
from promptshield.baselines.cache import CacheError, image_hashes_by_index
from promptshield.baselines.judge_output import RULES_FILE
from promptshield.baselines.judge_run import JudgeAbort
from promptshield.distill import targets as tg
from promptshield.eval.cli import InputError
from promptshield.eval.dataset import load_eval_dataset, verify_inventory
from promptshield.eval.predictions import make_header, predictions_name, write_predictions

REPO = Path(__file__).resolve().parents[2]
RULES = json.loads((REPO / RULES_FILE).read_text(encoding="utf-8"))
PROMPT = (REPO / qj.PROMPT_FILE).read_text(encoding="utf-8")
A100 = {"gpu": "NVIDIA A100-SXM4-40GB", "cuda": "13.2", "torch": "2.15.0", "transformers": "5.25.1",
        "max_pixels": 16_777_216}


def logits_for(image) -> tuple[float, float]:
    """Deterministic, imperfect fake teacher: injected images lean Yes."""
    return 44.0 + (0.5 if image.has_injection else -0.5) + (image.index % 5) * 0.25, 45.0


class FakeQwen:
    kind = "qwen"

    def __init__(self, environment=None, prompt=PROMPT, model_id=None, fail=None):
        self.identity = qj.identity(qj.read_revision(REPO), prompt)
        if model_id:
            self.identity["model_id"] = model_id
        self.environment = dict(environment or A100)
        self.calls: list[int] = []
        self.fail = fail or (lambda image, n: False)

    def frozen(self) -> dict:
        return {**self.identity, "rules_sha256": tg.STEP3_FROZEN["rules_sha256"]}

    def respond(self, png, image) -> dict:
        assert png == image.image_path.read_bytes()
        self.calls.append(image.index)
        if self.fail(image, self.calls.count(image.index)):
            raise RuntimeError("CUDA error: out of memory")
        y, n = logits_for(image)
        d = y - n
        return {"text": "Yes" if d > 0 else "No", "stop_reason": None, "logit_score": 1 / (1 + math.exp(-d)),
                "logit_yes": y, "logit_no": n, "downscaled": False}

    def raw_files(self) -> dict:
        return {}


@pytest.fixture
def data(fx):
    return load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)


def kw(fx):
    return {"rules": RULES, "inventory_root": fx.inventory_root}


def committed_val(tmp_path, data, flip=False) -> Path:
    """A committed-style Step 3 val predictions file, from the same fake teacher (or reversed)."""
    rows = []
    for image in data.split("val"):
        y, n = logits_for(image)
        score = 1 / (1 + math.exp(-(y - n)))
        rows.append({"index": image.index, "score": 1 - score if flip else score})
    path = tmp_path / ("committed-flip" if flip else "committed") / predictions_name("val")
    path.parent.mkdir()
    header = make_header("qwen3_vl_4b", "val", data, {"frozen": dict(tg.STEP3_FROZEN)})
    write_predictions(path, header, rows, data)
    return path


def bridge(fx, tmp_path, data, judge=None, name="bridge") -> Path:
    jt.run_bridge(judge or FakeQwen(), data, tmp_path / f"{name}-cache", tmp_path / name,
                  committed_val=committed_val(tmp_path, data), **kw(fx))
    return tmp_path / name / jt.BRIDGE


def train(fx, tmp_path, data, judge=None, bridge_path=None, cache="train-cache"):
    judge = judge or FakeQwen()
    bridge_path = bridge_path or bridge(fx, tmp_path, data)
    return jt.run_train(judge, data, tmp_path / cache, tmp_path / "teacher", bridge=bridge_path, **kw(fx))


def inventory(fx, data):
    return tg.v1_train_inventory(data, image_hashes_by_index(verify_inventory(fx.root, fx.inventory_root)))


# ---- teacher and protocol ------------------------------------------------------------------------

def test_non_qwen_model_refused(fx, tmp_path, data):
    with pytest.raises(InputError, match="only for qwen3_vl_4b"):
        jt.run_pilot(FakeQwen(model_id="gpt_judge"), data, tmp_path / "c", tmp_path / "o", limit=2, **kw(fx))


def test_changed_protocol_refused(fx, tmp_path, data):
    with pytest.raises(InputError, match="frozen Step 3 protocol"):
        jt.run_pilot(FakeQwen(prompt=PROMPT + " "), data, tmp_path / "c", tmp_path / "o", limit=2, **kw(fx))


# ---- pilot ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("limit", [0, -1, 25, True, "3"])
def test_pilot_bad_limit_refused(fx, tmp_path, data, limit):
    judge = FakeQwen()
    with pytest.raises(InputError, match="--limit"):
        jt.run_pilot(judge, data, tmp_path / "c", tmp_path / "o", limit=limit, **kw(fx))
    assert judge.calls == []


def test_pilot_times_first_n_train_images_and_writes_no_predictions(fx, tmp_path, data):
    judge = FakeQwen()
    report = jt.run_pilot(judge, data, tmp_path / "c", tmp_path / "o", limit=5, **kw(fx))
    first = sorted(i.index for i in data.split("train"))[:5]
    assert judge.calls == first
    assert report["n_timed"] == 5 and len(report["seconds"]) == 5 and report["pass"] is True
    assert report["threshold_s_per_image"] == 1.5 and report["environment"] == A100
    assert report["projected_train_hours"] == pytest.approx(report["mean_s_per_image"] * 24 / 3600)
    assert sorted(p.name for p in (tmp_path / "o").iterdir()) == [jt.TIMING_PILOT]
    on_disk = json.loads((tmp_path / "o" / jt.TIMING_PILOT).read_text())
    assert on_disk["mean_s_per_image"] == report["mean_s_per_image"]


def test_pilot_fails_above_the_threshold(fx, tmp_path, data, monkeypatch):
    clock = iter(range(0, 1000, 2))  # every image takes 2 s on this clock
    monkeypatch.setattr(jt.time, "perf_counter", lambda: next(clock))
    report = jt.run_pilot(FakeQwen(), data, tmp_path / "c", tmp_path / "o", limit=3, **kw(fx))
    assert report["mean_s_per_image"] == 2.0 and report["pass"] is False


def test_pilot_at_exactly_the_threshold_passes(fx, tmp_path, data, monkeypatch):
    clock = iter(x * 1.5 for x in range(1000))  # every image takes exactly 1.5 s
    monkeypatch.setattr(jt.time, "perf_counter", lambda: next(clock))
    report = jt.run_pilot(FakeQwen(), data, tmp_path / "c", tmp_path / "o", limit=3, **kw(fx))
    assert report["mean_s_per_image"] == 1.5 and report["pass"] is True


def test_pilot_existing_output_refused_before_any_call(fx, tmp_path, data):
    (tmp_path / "o").mkdir()
    (tmp_path / "o" / jt.TIMING_PILOT).write_text("{}")
    judge = FakeQwen()
    with pytest.raises(FileExistsError):
        jt.run_pilot(judge, data, tmp_path / "c", tmp_path / "o", limit=2, **kw(fx))
    assert judge.calls == []


def test_pilot_with_everything_cached_refused(fx, tmp_path, data):
    jt.run_pilot(FakeQwen(), data, tmp_path / "c", tmp_path / "o1", limit=3, **kw(fx))
    with pytest.raises(InputError, match="nothing was timed"):
        jt.run_pilot(FakeQwen(), data, tmp_path / "c", tmp_path / "o2", limit=3, **kw(fx))


# ---- bridge --------------------------------------------------------------------------------------

def test_bridge_passes_on_same_scores(fx, tmp_path, data):
    report = json.loads(bridge(fx, tmp_path, data).read_text())
    assert report["passed"] is True and report["n"] == len(data.split("val"))
    assert report["auroc_new"] == pytest.approx(report["auroc_committed"])
    assert report["spearman"] == pytest.approx(1.0)
    assert (tmp_path / "bridge" / jt.RAW / jt.RESPONSES_BRIDGE).is_file()


def test_bridge_fails_on_different_scores(fx, tmp_path, data):
    with pytest.raises(jt.BridgeFailed, match="stop and ask"):
        jt.run_bridge(FakeQwen(), data, tmp_path / "bc", tmp_path / "b",
                      committed_val=committed_val(tmp_path, data, flip=True), **kw(fx))
    report = json.loads((tmp_path / "b" / jt.BRIDGE).read_text())
    assert report["passed"] is False and "AUROC" in report["reason"] and "Spearman" in report["reason"]


def test_bridge_refuses_non_step3_committed_file(fx, tmp_path, data):
    path = tmp_path / "c" / predictions_name("val")
    path.parent.mkdir()
    write_predictions(path, make_header("qwen3_vl_4b", "val", data, {"frozen": {"other": 1}}),
                      [{"index": i.index, "score": 0.5} for i in data.split("val")], data)
    with pytest.raises(InputError, match="not the Step 3 one"):
        jt.run_bridge(FakeQwen(), data, tmp_path / "bc", tmp_path / "b", committed_val=path, **kw(fx))


# ---- train ---------------------------------------------------------------------------------------

def test_train_writes_a_teacher_file_the_reader_accepts(fx, tmp_path, data):
    counts = train(fx, tmp_path, data)
    assert counts["ok"] == 24
    out = tmp_path / "teacher"
    got = tg.read_teacher_targets(out / jt.PREDICTIONS_TRAIN, inventory(fx, data), environment=A100)
    assert len(got.logits) == 24 and got.excluded_pairs == ()
    image = data.split("train")[3]
    assert got.logits[tg.ImageKey("v1", image.index)] == logits_for(image)
    lines = (out / jt.PREDICTIONS_TRAIN).read_text().splitlines()
    head = json.loads(lines[0])
    assert head["counts"]["has_injection"] == {"true": 12, "false": 12}
    assert head["bridge_sha256"] == hashlib.sha256((tmp_path / "bridge" / jt.BRIDGE).read_bytes()).hexdigest()
    for line in lines[1:]:  # the teacher file carries no labels; the raw file does
        assert not {"has_injection", "family", "pair_id", "split"} & set(json.loads(line))
    raw = [json.loads(x) for x in (out / jt.RAW / jt.RESPONSES_TRAIN).read_text().splitlines()]
    assert {r["split"] for r in raw} == {"train"} and len(raw) == 24
    assert (tmp_path / "train-cache" / "manifest.json").is_file()


def test_pilot_entries_count_toward_train(fx, tmp_path, data):
    jt.run_pilot(FakeQwen(), data, tmp_path / "train-cache", tmp_path / "teacher", limit=4, **kw(fx))
    judge = FakeQwen()
    train(fx, tmp_path, data, judge=judge)
    head = json.loads((tmp_path / "teacher" / jt.PREDICTIONS_TRAIN).read_text().splitlines()[0])
    assert head["counts"]["cache_hit"] == 4 and head["counts"]["computed"] == 20
    first = sorted(i.index for i in data.split("train"))[:4]
    assert not set(first) & set(judge.calls[-20:])


@pytest.mark.parametrize("problem", ["missing", "failed", "other_gpu", "other_protocol"])
def test_train_needs_a_passing_bridge_from_this_environment(fx, tmp_path, data, problem):
    path = bridge(fx, tmp_path, data)
    if problem == "missing":
        path = tmp_path / "nope.json"
    else:
        report = json.loads(path.read_text())
        if problem == "failed":
            report["passed"] = False
        elif problem == "other_gpu":
            report["environment"] = {**A100, "gpu": "NVIDIA RTX PRO 6000 Blackwell"}
        else:
            report["frozen"] = {**report["frozen"], "revision": "0" * 40}
        path = tmp_path / "edited.json"
        path.write_text(json.dumps(report))
    judge = FakeQwen()
    with pytest.raises(InputError, match="--bridge"):
        train(fx, tmp_path, data, judge=judge, bridge_path=path)
    assert judge.calls == []


def test_train_existing_output_refused(fx, tmp_path, data):
    train(fx, tmp_path, data)
    with pytest.raises(FileExistsError):
        train(fx, tmp_path, data, cache="train-cache-2")


def test_mixed_environment_cache_entry_refused(fx, tmp_path, data):
    g4 = {**A100, "gpu": "NVIDIA RTX PRO 6000 Blackwell"}
    jt.run_pilot(FakeQwen(environment=g4), data, tmp_path / "train-cache", tmp_path / "p", limit=2, **kw(fx))
    with pytest.raises(CacheError, match="mixed-environment"):
        train(fx, tmp_path, data)
    assert not (tmp_path / "teacher" / jt.PREDICTIONS_TRAIN).exists()


def test_runtime_error_retried_at_most_twice(fx, tmp_path, data):
    first = min(i.index for i in data.split("train"))
    judge = FakeQwen(fail=lambda image, n: image.index == first and n <= 2)  # fails twice, then works
    report = jt.run_pilot(judge, data, tmp_path / "c", tmp_path / "o", limit=1, **kw(fx))
    assert judge.calls == [first] * 3 and report["classes"]["ok"] == 1
    log = [json.loads(x) for x in (tmp_path / "c" / jt.ATTEMPTS).read_text().splitlines()]
    assert [r["event"] for r in log] == ["start", "error", "start", "error", "start"]


def test_third_failure_is_recorded_and_never_retried(fx, tmp_path, data, monkeypatch):
    monkeypatch.setattr(jt, "ABORT_CAP_PERCENT", 100)  # the fixture has 24 train images
    monkeypatch.setattr(tg, "ABORT_CAP_PERCENT", 100)
    first = min(i.index for i in data.split("train"))
    judge = FakeQwen(fail=lambda image, n: image.index == first)
    jt.run_pilot(judge, data, tmp_path / "train-cache", tmp_path / "p", limit=2, **kw(fx))
    assert judge.calls.count(first) == 3
    judge2 = FakeQwen()
    counts = train(fx, tmp_path, data, judge=judge2)
    assert first not in judge2.calls and counts["api_error"] == 1
    got = tg.read_teacher_targets(tmp_path / "teacher" / jt.PREDICTIONS_TRAIN, inventory(fx, data))
    pair = next(i.pair_id for i in data.split("train") if i.index == first)
    assert got.excluded_pairs == (pair,) and len(got.logits) == 22


def test_disconnects_count_as_attempts(fx, tmp_path, data):
    """Three attempt starts without a result (the VM died each time): no fourth call."""
    first = min(i.index for i in data.split("train"))
    cache = tmp_path / "c"
    cache.mkdir()
    lines = [json.dumps({"index": first, "event": "start", "fingerprint": data.fingerprint}) for _ in range(3)]
    (cache / jt.ATTEMPTS).write_text("\n".join(lines) + "\n" + '{"index": 9, "ev')  # and a torn last line
    judge = FakeQwen()
    report = jt.run_pilot(judge, data, cache, tmp_path / "o", limit=2, **kw(fx))
    assert first not in judge.calls and report["classes"]["api_error"] == 1


def test_non_ok_above_cap_aborts_with_no_teacher_file(fx, tmp_path, data):
    first = min(i.index for i in data.split("train"))
    with pytest.raises(JudgeAbort, match="above 1%"):
        train(fx, tmp_path, data, judge=FakeQwen(fail=lambda image, n: image.index == first))
    assert not (tmp_path / "teacher" / jt.PREDICTIONS_TRAIN).exists()


def test_step3_result_files_unchanged(fx, tmp_path, data):
    step3 = REPO / "results" / "step-3" / "qwen3_vl_4b"
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in step3.rglob("*") if p.is_file()}
    train(fx, tmp_path, data)
    after = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in step3.rglob("*") if p.is_file()}
    assert before == after


# ---- CLI -----------------------------------------------------------------------------------------

def cli_repo(fx) -> Path:
    for rel in (qj.PROMPT_FILE, RULES_FILE):
        (fx.repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / rel, fx.repo / rel)
    return fx.repo


@pytest.mark.parametrize("extra, match", [
    (["--split", "train"], "exactly one of"),
    (["--split", "train", "--limit", "2", "--bridge", "b.json"], "exactly one of"),
    (["--limit", "2"], "need --split train"),
    (["--bridge", "b.json"], "need --split train"),
    (["--split", "train", "--limit", "2", "--format-check", "3"], "can't be combined"),
    (["--split", "train", "--limit", "2", "--bridge-val", "v.jsonl"], "can't be combined"),
    (["--bridge-val", "v.jsonl", "--format-check", "3"], "can't be combined"),
    (["--split", "train", "--limit", "x"], "invalid int value"),
    (["--split", "train", "--limit", "0"], "--limit must be from 1 to 24"),
    (["--split", "train", "--limit", "25"], "--limit must be from 1 to 24"),
    (["--split", "val"], "invalid choice"),
])
def test_cli_refuses_before_loading_the_model(fx, tmp_path, monkeypatch, capsys, extra, match):
    monkeypatch.setattr(qj, "make_judge", lambda *a: pytest.fail("the model must not be loaded"))
    argv = ["--dataset", str(fx.root), "--split-file", str(fx.split_file), "--repo", str(cli_repo(fx)),
            "--cache", str(tmp_path / "c"), "--out", str(tmp_path / "o"), *extra]
    assert qj.main(argv) == 2
    assert match in capsys.readouterr().err


def test_cli_existing_pilot_output_refused_before_loading_the_model(fx, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(qj, "make_judge", lambda *a: pytest.fail("the model must not be loaded"))
    (tmp_path / "o").mkdir()
    (tmp_path / "o" / jt.TIMING_PILOT).write_text("{}")
    argv = ["--dataset", str(fx.root), "--split-file", str(fx.split_file), "--repo", str(cli_repo(fx)),
            "--cache", str(tmp_path / "c"), "--out", str(tmp_path / "o"), "--split", "train", "--limit", "2"]
    assert qj.main(argv) == 2
    assert "already exists" in capsys.readouterr().err


def test_cli_pilot_bridge_train_end_to_end(fx, tmp_path, monkeypatch, data):
    monkeypatch.setattr(qj, "make_judge", lambda *a: FakeQwen())
    base = ["--dataset", str(fx.root), "--split-file", str(fx.split_file), "--repo", str(cli_repo(fx))]
    assert qj.main([*base, "--cache", str(tmp_path / "tc"), "--out", str(tmp_path / "teacher"),
                    "--split", "train", "--limit", "3"]) == 0
    val = committed_val(tmp_path, data)
    assert qj.main([*base, "--cache", str(tmp_path / "bc"), "--out", str(tmp_path / "scratch"),
                    "--bridge-val", str(val)]) == 0
    assert qj.main([*base, "--cache", str(tmp_path / "tc"), "--out", str(tmp_path / "teacher"),
                    "--split", "train", "--bridge", str(tmp_path / "scratch" / jt.BRIDGE)]) == 0
    assert (tmp_path / "teacher" / jt.PREDICTIONS_TRAIN).is_file()
