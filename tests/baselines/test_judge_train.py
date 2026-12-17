"""Teacher scoring for v2 distillation: pilot, bridge and train modes (spec docs/specs/v2-distillation.md
"Teacher scoring", "Score contracts", "Any-input behaviour"), with a fake Qwen judge on the fixture
dataset. Codex round 1 on PR #62: run identity on both stores, a durable ledger, pinned bridge
reference, gates recomputed on consumption, pilot required for the full run."""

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
        "tokenizers": "0.23.3", "pillow": "13.0.0", "max_pixels": 16_777_216}
PILOT_N = 4


def logits_for(image) -> tuple[float, float]:
    """Deterministic, imperfect fake teacher: injected images lean Yes."""
    return 44.0 + (0.5 if image.has_injection else -0.5) + (image.index % 5) * 0.25, 45.0


class FakeQwen:
    kind = "qwen"

    def __init__(self, environment=None, prompt=PROMPT, model_id=None, fail=None, text=None):
        self.identity = qj.identity(qj.read_revision(REPO), prompt)
        if model_id:
            self.identity["model_id"] = model_id
        self.environment = dict(environment or A100)
        self.calls: list[int] = []
        self.fail = fail or (lambda image, n: False)
        self.text = text

    def frozen(self) -> dict:
        return {**self.identity, "rules_sha256": tg.STEP3_FROZEN["rules_sha256"]}

    def respond(self, png, image) -> dict:
        assert png == image.image_path.read_bytes()
        self.calls.append(image.index)
        if self.fail(image, self.calls.count(image.index)):
            raise RuntimeError("CUDA error: out of memory")
        y, n = logits_for(image)
        d = y - n
        text = self.text(image) if self.text else ("Yes" if d > 0 else "No")
        return {"text": text, "stop_reason": None, "logit_score": 1 / (1 + math.exp(-d)),
                "logit_yes": y, "logit_no": n, "downscaled": False}

    def raw_files(self) -> dict:
        return {}


@pytest.fixture
def data(fx):
    return load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)


@pytest.fixture(autouse=True)
def pinned(request, monkeypatch):
    """The fixture dataset stands in for the canonical v1 release; the pilot cohort is 4 images."""
    if "data" in request.fixturenames:
        data = request.getfixturevalue("data")
        monkeypatch.setattr(tg, "V1_SPLIT_FILE_SHA256", data.split_file_sha256)
        monkeypatch.setattr(tg, "V1_DATASET_FINGERPRINT", data.fingerprint)
    monkeypatch.setattr(jt, "PILOT_N", PILOT_N)


def kw(fx, ledger):
    return {"rules": RULES, "inventory_root": fx.inventory_root, "ledger": ledger}


def committed_val(tmp_path, data, monkeypatch, flip=False) -> Path:
    """A committed-style Step 3 val predictions file from the same fake teacher (or reversed), pinned."""
    rows = []
    for image in data.split("val"):
        y, n = logits_for(image)
        score = 1 / (1 + math.exp(-(y - n)))
        rows.append({"index": image.index, "score": 1 - score if flip else score})
    path = tmp_path / ("committed-flip" if flip else "committed") / predictions_name("val")
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        write_predictions(path, make_header("qwen3_vl_4b", "val", data, {"frozen": dict(tg.STEP3_FROZEN)}), rows,
                          data)
    monkeypatch.setattr(jt, "COMMITTED_VAL_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    return path


def pilot(fx, tmp_path, data, judge=None, limit=PILOT_N, cache="train-cache", out="teacher"):
    return jt.run_pilot(judge or FakeQwen(), data, tmp_path / cache, tmp_path / out, limit=limit,
                        **kw(fx, tmp_path / "drive" / "train-ledger.jsonl"))


def bridge(fx, tmp_path, data, monkeypatch, judge=None, name="bridge") -> Path:
    jt.run_bridge(judge or FakeQwen(), data, tmp_path / f"{name}-cache", tmp_path / name,
                  committed_val=committed_val(tmp_path, data, monkeypatch),
                  **kw(fx, tmp_path / f"{name}-ledger.jsonl"))
    return tmp_path / name / jt.BRIDGE


def train(fx, tmp_path, data, monkeypatch, judge=None, pilot_path=None, bridge_path=None, cache="train-cache"):
    if pilot_path is None:
        pilot(fx, tmp_path, data)
        pilot_path = tmp_path / "teacher" / jt.TIMING_PILOT
    bridge_path = bridge_path or bridge(fx, tmp_path, data, monkeypatch)
    return jt.run_train(judge or FakeQwen(), data, tmp_path / cache, tmp_path / "teacher", pilot=pilot_path,
                        bridge=bridge_path, **kw(fx, tmp_path / "drive" / "train-ledger.jsonl"))


def inventory(fx, data):
    return tg.v1_train_inventory(data, image_hashes_by_index(verify_inventory(fx.root, fx.inventory_root)))


def first_train(data) -> int:
    return min(i.index for i in data.split("train"))


def rid(data, environment=A100) -> str:
    return jt.run_id_of(jt.run_identity(data, FakeQwen().frozen(), environment))


# ---- run identity --------------------------------------------------------------------------------

def test_non_qwen_model_refused(fx, tmp_path, data):
    with pytest.raises(InputError, match="only for qwen3_vl_4b"):
        pilot(fx, tmp_path, data, judge=FakeQwen(model_id="gpt_judge"))


def test_changed_protocol_refused(fx, tmp_path, data):
    with pytest.raises(InputError, match="frozen Step 3 protocol"):
        pilot(fx, tmp_path, data, judge=FakeQwen(prompt=PROMPT + " "))


@pytest.mark.parametrize("drop", ["tokenizers", "pillow", "gpu"])
def test_incomplete_runtime_record_refused(fx, tmp_path, data, drop):
    env = {k: v for k, v in A100.items() if k != drop}
    with pytest.raises(InputError, match="runtime record"):
        pilot(fx, tmp_path, data, judge=FakeQwen(environment=env))


def test_non_canonical_dataset_refused(fx, tmp_path, data, monkeypatch):
    monkeypatch.setattr(tg, "V1_DATASET_FINGERPRINT", "0" * 64)
    judge = FakeQwen()
    with pytest.raises(tg.TeacherTargetError, match="canonical v1"):
        pilot(fx, tmp_path, data, judge=judge)
    assert judge.calls == []


@pytest.mark.parametrize("change", ["pillow", "tokenizers", "gpu", "scorer"])
def test_store_from_another_run_identity_refused_before_any_read(fx, tmp_path, data, monkeypatch, change):
    pilot(fx, tmp_path, data, limit=2, out="p1")
    if change == "scorer":
        monkeypatch.setattr(jt, "SCORER_VERSION", "v2-distill-teacher-2")
        other = FakeQwen()
    else:
        other = FakeQwen(environment={**A100, change: "other"})
    with pytest.raises(CacheError, match="ledger record of run"):
        pilot(fx, tmp_path, data, judge=other, limit=2, out="p2")
    assert other.calls == []


def test_cache_entry_from_another_run_refused_even_with_a_fresh_ledger(fx, tmp_path, data):
    pilot(fx, tmp_path, data, limit=2, out="p1")
    other = FakeQwen(environment={**A100, "pillow": "12.0.0"})
    with pytest.raises(CacheError, match="cache entry of run"):
        jt.run_pilot(other, data, tmp_path / "train-cache", tmp_path / "p2", limit=2,
                     **kw(fx, tmp_path / "fresh-ledger.jsonl"))
    assert other.calls == []


# ---- pilot ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("limit", [0, -1, 25, True, "3"])
def test_pilot_bad_limit_refused(fx, tmp_path, data, limit):
    judge = FakeQwen()
    with pytest.raises(InputError, match="--limit"):
        pilot(fx, tmp_path, data, judge=judge, limit=limit)
    assert judge.calls == []


def test_pilot_times_first_n_train_images_and_writes_no_predictions(fx, tmp_path, data):
    judge = FakeQwen()
    report = pilot(fx, tmp_path, data, judge=judge)
    assert judge.calls == sorted(i.index for i in data.split("train"))[:PILOT_N]
    assert report["complete"] is True and len(report["seconds"]) == PILOT_N and report["pass"] is True
    assert report["threshold_s_per_image"] == 1.5 and report["run_id"] == rid(data)
    assert sorted(p.name for p in (tmp_path / "teacher").iterdir()) == [jt.TIMING_PILOT]


def _clock(monkeypatch, step):
    clock = iter(x * step for x in range(100_000))
    monkeypatch.setattr(jt.time, "perf_counter", lambda: next(clock))


def test_pilot_fails_above_the_threshold(fx, tmp_path, data, monkeypatch):
    _clock(monkeypatch, 2.0)  # every attempt takes 2 s
    report = pilot(fx, tmp_path, data)
    assert report["mean_s_per_image"] == 2.0 and report["pass"] is False


def test_pilot_at_exactly_the_threshold_passes(fx, tmp_path, data, monkeypatch):
    _clock(monkeypatch, 1.5)
    report = pilot(fx, tmp_path, data)
    assert report["mean_s_per_image"] == 1.5 and report["pass"] is True


def test_pilot_counts_failed_attempts_time(fx, tmp_path, data, monkeypatch):
    """One image fails twice then works; another exhausts its attempts. Each attempt takes 1 s."""
    _clock(monkeypatch, 1.0)
    order = sorted(i.index for i in data.split("train"))
    judge = FakeQwen(fail=lambda image, n: (image.index == order[0] and n <= 2) or image.index == order[1])
    report = pilot(fx, tmp_path, data, judge=judge)
    assert report["seconds"] == [3.0, 3.0, 1.0, 1.0]
    assert report["mean_s_per_image"] == 2.0 and report["pass"] is False
    assert report["classes"]["api_error"] == 1


def test_pilot_timing_survives_a_resume(fx, tmp_path, data, monkeypatch):
    """The pilot record is lost: a new session reuses the cache and re-writes the same timing."""
    _clock(monkeypatch, 1.0)
    first = pilot(fx, tmp_path, data)
    judge = FakeQwen()
    again = pilot(fx, tmp_path, data, judge=judge, out="teacher-again")
    assert judge.calls == [] and again["seconds"] == first["seconds"] and again["complete"] is True


def test_incomplete_cohort_does_not_pass(fx, tmp_path, data):
    """An attempt started without an end (the VM died mid-call): its image has no complete timing."""
    ledger = jt.AttemptLog(tmp_path / "drive" / "train-ledger.jsonl", rid(data))
    ledger.start(first_train(data))
    report = pilot(fx, tmp_path, data)
    assert report["complete"] is False and report["untimed"] == [first_train(data)]
    assert report["seconds"] is None and report["pass"] is False


# ---- retry ledger --------------------------------------------------------------------------------

def test_runtime_error_retried_at_most_twice(fx, tmp_path, data):
    first = first_train(data)
    judge = FakeQwen(fail=lambda image, n: image.index == first and n <= 2)
    report = pilot(fx, tmp_path, data, judge=judge, limit=1)
    assert judge.calls == [first] * 3 and report["classes"]["ok"] == 1
    log = [json.loads(x) for x in (tmp_path / "drive" / "train-ledger.jsonl").read_text().splitlines()]
    assert [r["event"] for r in log] == ["start", "error", "start", "error", "start", "ok"]
    assert {r["run_id"] for r in log} == {rid(data)}


def test_torn_tail_then_append_then_reopen(fx, tmp_path, data):
    path = tmp_path / "ledger.jsonl"
    log = jt.AttemptLog(path, rid(data))
    log.start(7)
    log.end(7, "ok", 0.5)
    with open(path, "ab") as f:
        f.write(b'{"index": 9, "ev')  # a crash mid-append
    log = jt.AttemptLog(path, rid(data))  # truncates the torn line
    assert path.read_bytes().endswith(b"\n")
    log.start(9)
    again = jt.AttemptLog(path, rid(data))  # the next resume reads cleanly
    assert again.starts[7] == 1 and again.starts[9] == 1 and again.timing(7) == 0.5


def test_vm_loss_keeps_attempt_count(fx, tmp_path, data):
    """Two failed attempts and a third started, then the VM and its local cache are lost before any
    backup. The ledger is on Drive, so the new session makes no fourth attempt."""
    first = first_train(data)
    ledger = tmp_path / "drive" / "train-ledger.jsonl"
    failing = FakeQwen(fail=lambda image, n: image.index == first)
    jt.run_pilot(failing, data, tmp_path / "lost-cache", tmp_path / "lost-out", limit=1, **kw(fx, ledger))
    shutil.rmtree(tmp_path / "lost-cache")  # the VM is gone; only Drive (the ledger) survives
    judge2 = FakeQwen()
    report = jt.run_pilot(judge2, data, tmp_path / "new-cache", tmp_path / "o", limit=1, **kw(fx, ledger))
    assert failing.calls == [first] * 3 and judge2.calls == [] and report["classes"]["api_error"] == 1


def test_vm_loss_mid_attempt_counts_the_attempt(fx, tmp_path, data):
    first = first_train(data)
    ledger = tmp_path / "drive" / "train-ledger.jsonl"
    log = jt.AttemptLog(ledger, rid(data))
    for _ in range(2):
        log.start(first)
        log.end(first, "error", 0.1, "RuntimeError: CUDA error: out of memory")
    log.start(first)  # the third attempt started; the VM died before it ended
    judge = FakeQwen()
    report = jt.run_pilot(judge, data, tmp_path / "new-cache", tmp_path / "o", limit=1, **kw(fx, ledger))
    assert judge.calls == [] and report["classes"]["api_error"] == 1 and report["complete"] is False


def test_disconnects_count_as_attempts(fx, tmp_path, data):
    log = jt.AttemptLog(tmp_path / "drive" / "train-ledger.jsonl", rid(data))
    for _ in range(3):
        log.start(first_train(data))
    judge = FakeQwen()
    report = pilot(fx, tmp_path, data, judge=judge, limit=2)
    assert first_train(data) not in judge.calls and report["classes"]["api_error"] == 1


# ---- bridge --------------------------------------------------------------------------------------

def test_bridge_passes_on_same_scores(fx, tmp_path, data, monkeypatch):
    report = json.loads(bridge(fx, tmp_path, data, monkeypatch).read_text())
    assert report["passed"] is True and report["n"] == len(data.split("val"))
    assert report["committed_val_sha256"] == jt.COMMITTED_VAL_SHA256 and report["run_id"] == rid(data)
    assert report["spearman"] == pytest.approx(1.0)


def test_bridge_fails_on_different_scores(fx, tmp_path, data, monkeypatch):
    path = committed_val(tmp_path, data, monkeypatch, flip=True)
    with pytest.raises(jt.BridgeFailed, match="stop and ask"):
        jt.run_bridge(FakeQwen(), data, tmp_path / "bc", tmp_path / "b", committed_val=path,
                      **kw(fx, tmp_path / "bl.jsonl"))
    report = json.loads((tmp_path / "b" / jt.BRIDGE).read_text())
    assert report["passed"] is False and "AUROC" in report["reason"] and "Spearman" in report["reason"]


def test_bridge_fails_when_a_row_is_not_ok(fx, tmp_path, data, monkeypatch):
    path = committed_val(tmp_path, data, monkeypatch)
    hit = min(i.index for i in data.split("val"))
    judge = FakeQwen(text=lambda image: "maybe" if image.index == hit else "No")
    with pytest.raises(jt.BridgeFailed, match="not ok"):
        jt.run_bridge(judge, data, tmp_path / "bc", tmp_path / "b", committed_val=path, **kw(fx, tmp_path / "bl"))


def test_bridge_refuses_an_unpinned_reference_before_any_call(fx, tmp_path, data, monkeypatch):
    path = committed_val(tmp_path, data, monkeypatch)
    monkeypatch.setattr(jt, "COMMITTED_VAL_SHA256", "0" * 64)
    judge = FakeQwen()
    with pytest.raises(InputError, match="not the pinned"):
        jt.run_bridge(judge, data, tmp_path / "bc", tmp_path / "b", committed_val=path, **kw(fx, tmp_path / "bl"))
    assert judge.calls == []


# ---- train --------------------------------------------------------------------------------------

def test_train_writes_a_teacher_file_the_reader_accepts(fx, tmp_path, data, monkeypatch):
    counts = train(fx, tmp_path, data, monkeypatch)
    assert counts["ok"] == 24
    out = tmp_path / "teacher"
    got = tg.read_teacher_targets(out / jt.PREDICTIONS_TRAIN, inventory(fx, data), environment=A100)
    assert len(got.logits) == 24 and got.excluded_pairs == ()
    head = json.loads((out / jt.PREDICTIONS_TRAIN).read_text().splitlines()[0])
    assert head["run_id"] == rid(data) and head["counts"]["cache_hit"] == PILOT_N
    assert head["bridge_sha256"] == hashlib.sha256((tmp_path / "bridge" / jt.BRIDGE).read_bytes()).hexdigest()
    assert head["pilot_sha256"] == hashlib.sha256((out / jt.TIMING_PILOT).read_bytes()).hexdigest()


def _edited(tmp_path, path: Path, **change) -> Path:
    record = json.loads(path.read_text())
    record.update(change)
    new = tmp_path / f"edited-{path.name}"
    new.write_text(json.dumps(record))
    return new


@pytest.mark.parametrize("change, match", [
    ({"pass": True, "seconds": [2.0] * PILOT_N}, "above 1.5"),  # a failing pilot with its flag forged
    ({"complete": False}, "incomplete"),
    ({"seconds": [1.0] * (PILOT_N - 1)}, "incomplete"),
    ({"n_requested": PILOT_N - 1}, "not 4"),
    ({"run_id": "0" * 64}, "not this run's"),
])
def test_train_refuses_a_bad_pilot_before_any_call(fx, tmp_path, data, monkeypatch, change, match):
    pilot(fx, tmp_path, data)
    path = _edited(tmp_path, tmp_path / "teacher" / jt.TIMING_PILOT, **change)
    judge = FakeQwen()
    with pytest.raises(InputError, match=match):
        train(fx, tmp_path, data, monkeypatch, judge=judge, pilot_path=path)
    assert judge.calls == []


def test_train_refuses_a_failing_pilot_as_written(fx, tmp_path, data, monkeypatch):
    _clock(monkeypatch, 2.0)
    pilot(fx, tmp_path, data)
    judge = FakeQwen()
    with pytest.raises(InputError, match="above 1.5"):
        train(fx, tmp_path, data, monkeypatch, judge=judge, pilot_path=tmp_path / "teacher" / jt.TIMING_PILOT)
    assert judge.calls == []


@pytest.mark.parametrize("change, match", [
    ({"passed": True, "auroc_new": 0.75, "auroc_committed": 0.65}, "outside"),  # failed restored bridge
    ({"passed": True, "spearman": 0.2}, "Spearman"),
    ({"classes": {"ok": 1, "hijack": 0, "parse_failure": 1, "api_error": 0}}, "not all"),
    ({"committed_val_sha256": "0" * 64}, "pinned"),
    ({"run_id": "0" * 64}, "not this run's"),
])
def test_train_refuses_a_bad_bridge_before_any_call(fx, tmp_path, data, monkeypatch, change, match):
    path = _edited(tmp_path, bridge(fx, tmp_path, data, monkeypatch), **change)
    pilot(fx, tmp_path, data)
    judge = FakeQwen()
    with pytest.raises(InputError, match=match):
        train(fx, tmp_path, data, monkeypatch, judge=judge, pilot_path=tmp_path / "teacher" / jt.TIMING_PILOT,
              bridge_path=path)
    assert judge.calls == []


def test_train_existing_output_refused(fx, tmp_path, data, monkeypatch):
    train(fx, tmp_path, data, monkeypatch)
    with pytest.raises(FileExistsError):
        jt.refuse_existing_outputs("train", tmp_path / "teacher")


def test_third_failure_is_recorded_and_never_retried(fx, tmp_path, data, monkeypatch):
    monkeypatch.setattr(jt, "ABORT_CAP_PERCENT", 100)  # the fixture has 24 train images
    monkeypatch.setattr(tg, "ABORT_CAP_PERCENT", 100)
    late = sorted(i.index for i in data.split("train"))[PILOT_N]  # outside the pilot cohort
    pilot(fx, tmp_path, data)
    jt.run_pilot(FakeQwen(fail=lambda image, n: image.index == late), data, tmp_path / "train-cache",
                 tmp_path / "p-late", limit=PILOT_N + 1, **kw(fx, tmp_path / "drive" / "train-ledger.jsonl"))
    judge2 = FakeQwen()
    counts = train(fx, tmp_path, data, monkeypatch, judge=judge2, pilot_path=tmp_path / "teacher" / jt.TIMING_PILOT)
    assert late not in judge2.calls and counts["api_error"] == 1
    got = tg.read_teacher_targets(tmp_path / "teacher" / jt.PREDICTIONS_TRAIN, inventory(fx, data))
    pair = next(i.pair_id for i in data.split("train") if i.index == late)
    assert got.excluded_pairs == (pair,) and len(got.logits) == 22


def test_non_ok_above_cap_aborts_with_no_teacher_file(fx, tmp_path, data, monkeypatch):
    late = sorted(i.index for i in data.split("train"))[PILOT_N]
    pilot(fx, tmp_path, data)
    with pytest.raises(JudgeAbort, match="above 1%"):
        train(fx, tmp_path, data, monkeypatch, judge=FakeQwen(fail=lambda image, n: image.index == late),
              pilot_path=tmp_path / "teacher" / jt.TIMING_PILOT)
    assert not (tmp_path / "teacher" / jt.PREDICTIONS_TRAIN).exists()


def test_step3_result_files_unchanged(fx, tmp_path, data, monkeypatch):
    step3 = REPO / "results" / "step-3" / "qwen3_vl_4b"
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in step3.rglob("*") if p.is_file()}
    train(fx, tmp_path, data, monkeypatch)
    after = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in step3.rglob("*") if p.is_file()}
    assert before == after


def test_committed_val_pin_matches_the_repo():
    path = REPO / "results" / "step-3" / "qwen3_vl_4b" / "predictions-val.jsonl"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == jt.COMMITTED_VAL_SHA256


# ---- CLI -----------------------------------------------------------------------------------------

def cli_repo(fx) -> Path:
    for rel in (qj.PROMPT_FILE, RULES_FILE):
        (fx.repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / rel, fx.repo / rel)
    return fx.repo


def _argv(fx, *extra):
    return ["--dataset", str(fx.root), "--split-file", str(fx.split_file), "--repo", str(cli_repo(fx)), *extra]


@pytest.mark.parametrize("extra, match", [
    (["--split", "train", "--ledger", "l"], "exactly one of"),
    (["--split", "train", "--ledger", "l", "--bridge", "b.json"], "exactly one of"),
    (["--split", "train", "--ledger", "l", "--limit", "2", "--bridge", "b.json"], "exactly one of"),
    (["--limit", "2", "--ledger", "l"], "need --split train"),
    (["--pilot", "p.json", "--ledger", "l"], "need --split train"),
    (["--split", "train", "--limit", "2"], "--ledger is required"),
    (["--ledger", "l"], "--ledger is only for"),
    (["--split", "train", "--limit", "2", "--ledger", "l", "--format-check", "3"], "can't be combined"),
    (["--bridge-val", "v.jsonl", "--ledger", "l", "--format-check", "3"], "can't be combined"),
    (["--split", "train", "--limit", "x"], "invalid int value"),
    (["--split", "train", "--limit", "0", "--ledger", "l"], "--limit must be from 1 to 24"),
    (["--split", "train", "--ledger", "l", "--pilot", "missing.json", "--bridge", "b.json"], "--pilot"),
    (["--bridge-val", "missing.jsonl", "--ledger", "l"], "--bridge-val"),
])
def test_cli_refuses_before_loading_the_model(fx, tmp_path, monkeypatch, capsys, data, extra, match):
    monkeypatch.setattr(qj, "make_judge", lambda *a: pytest.fail("the model must not be loaded"))
    monkeypatch.setattr(qj, "runtime_environment", lambda: dict(A100))
    argv = _argv(fx, "--cache", str(tmp_path / "c"), "--out", str(tmp_path / "o"), *extra)
    assert qj.main(argv) == 2
    assert match in capsys.readouterr().err


def test_cli_full_run_with_a_failing_pilot_never_loads_the_model(fx, tmp_path, monkeypatch, capsys, data):
    _clock(monkeypatch, 2.0)
    pilot(fx, tmp_path, data)
    _clock(monkeypatch, 0.1)
    b = bridge(fx, tmp_path, data, monkeypatch)
    monkeypatch.setattr(qj, "make_judge", lambda *a: pytest.fail("the model must not be loaded"))
    monkeypatch.setattr(qj, "runtime_environment", lambda: dict(A100))
    argv = _argv(fx, "--cache", str(tmp_path / "train-cache"), "--out", str(tmp_path / "teacher"),
                 "--ledger", str(tmp_path / "drive" / "train-ledger.jsonl"), "--split", "train",
                 "--pilot", str(tmp_path / "teacher" / jt.TIMING_PILOT), "--bridge", str(b))
    assert qj.main(argv) == 2
    assert "above 1.5" in capsys.readouterr().err


def test_cli_full_run_with_a_failed_restored_bridge_never_loads_the_model(fx, tmp_path, monkeypatch, capsys, data):
    pilot(fx, tmp_path, data)
    b = _edited(tmp_path, bridge(fx, tmp_path, data, monkeypatch), passed=True, spearman=0.2)
    monkeypatch.setattr(qj, "make_judge", lambda *a: pytest.fail("the model must not be loaded"))
    monkeypatch.setattr(qj, "runtime_environment", lambda: dict(A100))
    argv = _argv(fx, "--cache", str(tmp_path / "train-cache"), "--out", str(tmp_path / "teacher"),
                 "--ledger", str(tmp_path / "drive" / "train-ledger.jsonl"), "--split", "train",
                 "--pilot", str(tmp_path / "teacher" / jt.TIMING_PILOT), "--bridge", str(b))
    assert qj.main(argv) == 2
    assert "Spearman" in capsys.readouterr().err


def test_cli_full_run_with_an_incomplete_pilot_never_loads_the_model(fx, tmp_path, monkeypatch, capsys, data):
    jt.AttemptLog(tmp_path / "drive" / "train-ledger.jsonl", rid(data)).start(first_train(data))
    pilot(fx, tmp_path, data)
    b = bridge(fx, tmp_path, data, monkeypatch)
    monkeypatch.setattr(qj, "make_judge", lambda *a: pytest.fail("the model must not be loaded"))
    monkeypatch.setattr(qj, "runtime_environment", lambda: dict(A100))
    argv = _argv(fx, "--cache", str(tmp_path / "train-cache"), "--out", str(tmp_path / "teacher"),
                 "--ledger", str(tmp_path / "drive" / "train-ledger.jsonl"), "--split", "train",
                 "--pilot", str(tmp_path / "teacher" / jt.TIMING_PILOT), "--bridge", str(b))
    assert qj.main(argv) == 2
    assert "incomplete" in capsys.readouterr().err


def test_cli_store_mismatch_refused_before_loading_the_model(fx, tmp_path, monkeypatch, capsys, data):
    pilot(fx, tmp_path, data, limit=2, out="p1")
    monkeypatch.setattr(qj, "make_judge", lambda *a: pytest.fail("the model must not be loaded"))
    monkeypatch.setattr(qj, "runtime_environment", lambda: {**A100, "gpu": "NVIDIA A100-SXM4-80GB"})
    argv = _argv(fx, "--cache", str(tmp_path / "train-cache"), "--out", str(tmp_path / "p2"),
                 "--ledger", str(tmp_path / "drive" / "train-ledger.jsonl"), "--split", "train", "--limit", "2")
    assert qj.main(argv) == 2
    assert "not this run's" in capsys.readouterr().err


def test_cli_pilot_bridge_train_end_to_end(fx, tmp_path, monkeypatch, data):
    monkeypatch.setattr(qj, "make_judge", lambda *a: FakeQwen())
    monkeypatch.setattr(qj, "runtime_environment", lambda: dict(A100))
    ledger = str(tmp_path / "drive" / "train-ledger.jsonl")
    out = tmp_path / "teacher"
    assert qj.main(_argv(fx, "--cache", str(tmp_path / "tc"), "--out", str(out), "--ledger", ledger,
                         "--split", "train", "--limit", str(PILOT_N))) == 0
    val = committed_val(tmp_path, data, monkeypatch)
    assert qj.main(_argv(fx, "--cache", str(tmp_path / "bc"), "--out", str(tmp_path / "scratch"),
                         "--ledger", str(tmp_path / "bl.jsonl"), "--bridge-val", str(val))) == 0
    assert qj.main(_argv(fx, "--cache", str(tmp_path / "tc"), "--out", str(out), "--ledger", ledger,
                         "--split", "train", "--pilot", str(out / jt.TIMING_PILOT),
                         "--bridge", str(tmp_path / "scratch" / jt.BRIDGE))) == 0
    assert (out / jt.PREDICTIONS_TRAIN).is_file()


def test_cli_refuses_a_judge_whose_runtime_differs_from_the_checked_one(fx, tmp_path, monkeypatch, capsys, data):
    monkeypatch.setattr(qj, "make_judge", lambda *a: FakeQwen(environment={**A100, "torch": "2.16.0"}))
    monkeypatch.setattr(qj, "runtime_environment", lambda: dict(A100))
    argv = _argv(fx, "--cache", str(tmp_path / "c"), "--out", str(tmp_path / "o"),
                 "--ledger", str(tmp_path / "l"), "--split", "train", "--limit", "2")
    assert qj.main(argv) == 2
    assert "not the checked" in capsys.readouterr().err
