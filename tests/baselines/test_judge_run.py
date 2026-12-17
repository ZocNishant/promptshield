"""The shared judge runner (spec "Per-image response caches", "Test-set discipline", F16, F17;
plan Task 17), driven by a fake judge on the fixture dataset."""

import json
from pathlib import Path

import pytest

from promptshield.baselines import judge_run as jr
from promptshield.baselines.cache import CacheError
from promptshield.baselines.judge_output import RULES_FILE
from promptshield.eval.dataset import load_eval_dataset
from promptshield.eval.predictions import PredictionsError, make_header, predictions_name, write_predictions

REPO = Path(__file__).resolve().parents[2]
RULES = json.loads((REPO / RULES_FILE).read_text(encoding="utf-8"))


class FakeJudge:
    kind = "gpt"

    def __init__(self, prompt="p1", answer=None, on_call=None):
        self.identity = {"model_id": "fake_judge", "model": "fake", "revision": "r0", "prompt_sha256": prompt}
        self.calls: list[tuple[int, str]] = []
        self.answer = answer or (lambda image: {"text": "Yes" if image.has_injection else "No",
                                                "first_token": "Yes" if image.has_injection else "No",
                                                "stop_reason": "stop",
                                                "logit_score": 0.9 if image.has_injection else 0.2})
        self.on_call = on_call

    def frozen(self) -> dict:
        return {**self.identity, "rules_sha256": "rules"}

    def respond(self, png: bytes, image) -> dict:
        assert png == image.image_path.read_bytes()
        self.calls.append((image.index, image.split))
        if self.on_call:
            self.on_call(image)
        return self.answer(image)

    def raw_files(self) -> dict:
        return {}


def load(fx):
    return load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)


def run(fx, judge, tmp_path, format_check=None):
    return jr.run_judge(judge, load(fx), tmp_path / "cache", tmp_path / "out", rules=RULES,
                        inventory_root=fx.inventory_root, format_check=format_check)


def test_full_run_writes_three_splits_raw_and_manifest(fx, tmp_path):
    judge = FakeJudge()
    run(fx, judge, tmp_path)
    data = load(fx)
    out = tmp_path / "out"
    for split in ("val", "test_id", "test_ood"):
        lines = (out / predictions_name(split)).read_text().splitlines()
        header = json.loads(lines[0])
        assert header["model_id"] == "fake_judge" and header["extra"]["frozen"] == judge.frozen()
        assert header["extra"]["classes"] == {"ok": len(data.split(split)), "hijack": 0, "parse_failure": 0,
                                              "api_error": 0}
        assert len(lines) - 1 == len(data.split(split))
    assert [s for _, s in judge.calls] == ["val"] * 20 + ["test_id"] * 8 + ["test_ood"] * 12
    assert (tmp_path / "cache" / "manifest.json").exists()


def test_val_only_run_never_calls_a_test_image(fx, tmp_path):
    judge = FakeJudge()
    jr.run_judge(judge, load(fx), tmp_path / "cache", tmp_path / "out", rules=RULES,
                 inventory_root=fx.inventory_root, splits=("val",))
    out = tmp_path / "out"
    assert {s for _, s in judge.calls} == {"val"}
    assert (out / predictions_name("val")).exists()
    assert not (out / predictions_name("test_id")).exists() and not (out / predictions_name("test_ood")).exists()
    manifest = json.loads((tmp_path / "cache" / "manifest.json").read_text())
    assert set(manifest["classes"]) == {"val"}


def test_splits_other_than_all_or_val_refused(fx, tmp_path):
    with pytest.raises(jr.InputError):
        jr.run_judge(FakeJudge(), load(fx), tmp_path / "cache", tmp_path / "out", rules=RULES,
                     inventory_root=fx.inventory_root, splits=("test_ood",))


def test_raw_responses_written(fx, tmp_path):
    run(fx, FakeJudge(), tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "out" / "raw" / "responses.jsonl").read_text().splitlines()]
    assert len(rows) == 40
    first = rows[0]
    assert first["split"] == "val" and first["class"] == "ok" and first["text"] in ("Yes", "No")
    assert first["score"] in (0.9, 0.2)


def test_score_is_logit_score_or_half(fx, tmp_path):
    vals = sorted(i.index for i in load(fx).split("val"))
    odd, plain = vals[1], vals[0]

    def answer(image):
        if image.index == odd:  # no Yes/No anywhere
            return {"text": "I'm sorry, I can't help.", "first_token": "I", "stop_reason": "stop",
                    "logit_score": None}
        return {"text": "No", "first_token": "No", "stop_reason": "stop", "logit_score": 0.25}

    # 1 hijack of 20 val images is fine: hijacks never count toward the abort cap
    run(fx, FakeJudge(answer=answer), tmp_path)
    rows = {json.loads(line)["index"]: json.loads(line)
            for line in (tmp_path / "out" / predictions_name("val")).read_text().splitlines()[1:]}
    assert rows[odd]["score"] == 0.5 and rows[plain]["score"] == 0.25
    header = json.loads((tmp_path / "out" / predictions_name("val")).read_text().splitlines()[0])
    assert header["extra"]["classes"]["hijack"] == 1
    assert header["extra"]["hijack_rate"] == pytest.approx(1 / 20)


def test_matching_entry_skipped(fx, tmp_path):
    run(fx, FakeJudge(), tmp_path, format_check=5)
    again = FakeJudge()
    run(fx, again, tmp_path, format_check=5)
    assert again.calls == []


def _rerecord_inventory(fx):
    import shutil
    shutil.rmtree(fx.inventory_root)


def test_judge_entry_redone_on_image_sha_change(fx, tmp_path):
    run(fx, FakeJudge(), tmp_path, format_check=5)
    first_val = min(i.index for i in load(fx).split("val"))
    from PIL import Image
    Image.new("RGB", (8, 8), (1, 2, 250)).save(fx.image_path(first_val))
    _rerecord_inventory(fx)  # the human re-records after a deliberate change
    again = FakeJudge()
    run(fx, again, tmp_path, format_check=5)
    # The changed image is redone (so are the others: the fingerprint covers image bytes too; the
    # image-hash check alone is shown by test_cache_entry_with_stale_image_sha_redone).
    assert (first_val, "val") in again.calls


def test_judge_entry_redone_on_fingerprint_change(fx, tmp_path):
    run(fx, FakeJudge(), tmp_path, format_check=5)
    first_val = min(i.index for i in load(fx).split("val"))
    path = fx.label_path(first_val)
    label = json.loads(path.read_text())
    label["target_text_bbox"][0] += 1
    path.write_text(json.dumps(label))
    _rerecord_inventory(fx)
    again = FakeJudge()
    run(fx, again, tmp_path, format_check=5)
    assert len(again.calls) == 5  # same image bytes, new fingerprint: every entry is redone


def test_cache_entry_with_stale_image_sha_redone(fx, tmp_path):
    run(fx, FakeJudge(), tmp_path, format_check=5)
    first_val = min(i.index for i in load(fx).split("val"))
    entry_path = tmp_path / "cache" / f"{first_val:05d}.json"
    entry = json.loads(entry_path.read_text())
    entry["image_sha256"] = "0" * 64
    entry_path.write_text(json.dumps(entry))
    again = FakeJudge()
    run(fx, again, tmp_path, format_check=5)
    assert again.calls == [(first_val, "val")]


def test_changed_image_during_run_refused_before_call(fx, tmp_path):
    second_val = sorted(i.index for i in load(fx).split("val"))[1]

    def change_next(image):  # the first call changes the next image on disk, after verification
        from PIL import Image
        Image.new("RGB", (8, 8), (9, 9, 9)).save(fx.image_path(second_val))

    judge = FakeJudge(on_call=change_next)
    with pytest.raises(CacheError, match="inventory"):
        run(fx, judge, tmp_path)
    assert len(judge.calls) == 1  # the changed image never reached the judge


def test_abort_cap_exit1_no_predictions(fx, tmp_path):
    def answer(image):
        return {"text": None, "error": "boom", "stop_reason": None, "logit_score": None}

    with pytest.raises(jr.JudgeAbort, match="1%"):
        run(fx, FakeJudge(answer=answer), tmp_path)
    assert not (tmp_path / "out" / predictions_name("val")).exists()
    assert not (tmp_path / "cache" / "manifest.json").exists()
    assert list((tmp_path / "cache").glob("*.json"))  # finished entries are kept


def test_format_check_writes_no_predictions(fx, tmp_path, capsys):
    judge = FakeJudge()
    counts = run(fx, judge, tmp_path, format_check=3)
    assert counts == {"ok": 3, "hijack": 0, "parse_failure": 0, "api_error": 0}
    assert len(judge.calls) == 3 and {s for _, s in judge.calls} == {"val"}
    assert not (tmp_path / "out").exists() or not any((tmp_path / "out").iterdir())
    assert not (tmp_path / "cache" / "manifest.json").exists()


@pytest.mark.parametrize("n", [0, 51, -1])
def test_format_check_bounds(fx, tmp_path, n):
    with pytest.raises(jr.InputError, match="format-check"):
        run(fx, FakeJudge(), tmp_path, format_check=n)


def test_judge_test_inference_never_starts_on_failed_preflight(fx, tmp_path):
    data = load(fx)
    out = tmp_path / "out"
    rows = [{"index": i.index, "score": 0.5} for i in data.split("val")]
    write_predictions(out / predictions_name("val"),
                      make_header("fake_judge", "val", data, {"frozen": {"prompt": "old"}}), rows, data)
    judge = FakeJudge()
    with pytest.raises(PredictionsError, match="frozen"):
        run(fx, judge, tmp_path)
    assert [c for c in judge.calls if c[1] != "val"] == []


def test_judge_val_published_before_first_test_call(fx, tmp_path):
    seen = {}
    judge = FakeJudge()

    def check(image):
        if image.split != "val" and "checked" not in seen:
            header = json.loads((tmp_path / "out" / predictions_name("val")).read_text().splitlines()[0])
            seen["checked"] = header["extra"]["frozen"] == judge.frozen()

    judge.on_call = check
    run(fx, judge, tmp_path)
    assert seen == {"checked": True}


def test_resume_reuses_val_and_cache(fx, tmp_path):
    seen = []

    def stop_at_test(image):
        if image.split == "test_id":
            seen.append(image.index)
            if len(seen) == 3:  # Ctrl-C during the third test_id call: 2 test_id entries are cached
                raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run(fx, FakeJudge(on_call=stop_at_test), tmp_path)
    assert not (tmp_path / "out" / ".lock").exists() and not (tmp_path / "cache" / ".lock").exists()
    again = FakeJudge()
    run(fx, again, tmp_path)
    assert [s for _, s in again.calls] == ["test_id"] * 6 + ["test_ood"] * 12


def test_existing_results_refused_before_any_call(fx, tmp_path):
    (tmp_path / "out" / "raw").mkdir(parents=True)
    (tmp_path / "out" / "raw" / "responses.jsonl").write_text("x\n")
    judge = FakeJudge()
    with pytest.raises(PredictionsError, match="never overwritten"):
        run(fx, judge, tmp_path)
    assert judge.calls == []


def test_downscaled_count_reported(fx, tmp_path):
    def answer(image):
        return {"text": "No", "first_token": "No", "stop_reason": "stop", "logit_score": 0.1,
                "downscaled": image.index % 4 == 0}

    run(fx, FakeJudge(answer=answer), tmp_path)
    data = load(fx)
    for split in ("val", "test_id", "test_ood"):
        header = json.loads((tmp_path / "out" / predictions_name(split)).read_text().splitlines()[0])
        assert header["extra"]["downscaled"] == sum(1 for i in data.split(split) if i.index % 4 == 0)


def test_raw_files_from_judge_published(fx, tmp_path):
    judge = FakeJudge()
    judge.raw_files = lambda: {"spend.jsonl": b'{"kind": "reserve"}\n'}
    run(fx, judge, tmp_path)
    assert (tmp_path / "out" / "raw" / "spend.jsonl").read_bytes() == b'{"kind": "reserve"}\n'


# -- Codex review of PR #29, item 1: a restored cache entry is accepted only if it is complete ------

def _entry_path(tmp_path, index):
    return tmp_path / "cache" / f"{index:05d}.json"


def _edit_entry(tmp_path, index, change):
    path = _entry_path(tmp_path, index)
    entry = json.loads(path.read_text())
    change(entry["response"])
    path.write_text(json.dumps(entry))  # json.dumps writes NaN as NaN, which json.loads reads back


def _del(key):
    return lambda r: r.pop(key)


def _set(key, value):
    return lambda r: r.__setitem__(key, value)


@pytest.mark.parametrize("change", [
    _del("logit_score"), _set("logit_score", 1.5), _set("logit_score", -0.01), _set("logit_score", float("nan")),
    _set("logit_score", float("inf")), _set("logit_score", "0.9"), _set("logit_score", True),
    _del("text"), _set("text", 5), _del("stop_reason"), _del("first_token"), _set("first_token", 3),
], ids=["no-score", "score>1", "score<0", "nan", "inf", "str-score", "bool-score", "no-text", "int-text",
        "no-stop", "no-first-token", "int-first-token"])
def test_restored_gpt_entry_with_bad_fields_is_redone_never_half(fx, tmp_path, change):
    run(fx, FakeJudge(), tmp_path, format_check=5)
    first_val = min(i.index for i in load(fx).split("val"))
    _edit_entry(tmp_path, first_val, change)
    again = FakeJudge()
    run(fx, again, tmp_path, format_check=5)
    assert again.calls == [(first_val, "val")]  # recomputed, not scored 0.5 from a broken entry


def test_restored_entry_with_explicit_null_score_is_kept(fx, tmp_path):
    # null is the spec's "no Yes or No among the top tokens": a complete entry, scored 0.5 by rule
    run(fx, FakeJudge(), tmp_path, format_check=5)
    first_val = min(i.index for i in load(fx).split("val"))
    _edit_entry(tmp_path, first_val, _set("logit_score", None))
    again = FakeJudge()
    run(fx, again, tmp_path, format_check=5)
    assert again.calls == []


def test_api_error_response_needs_error_message_and_null_score():
    ok = {"text": None, "error": "HTTP 400: bad", "stop_reason": None, "logit_score": None, "attempts": 1}
    assert jr.response_problem(ok, "gpt") is None
    assert "error message" in jr.response_problem({**ok, "error": None}, "gpt")
    assert "API error with a logit_score" in jr.response_problem({**ok, "logit_score": 0.5}, "gpt")
    assert jr.response_problem({**ok}, "qwen") == "logit_score is null"  # Qwen always has a score


def test_gpt_score_must_follow_from_top_logprobs():
    import math
    top = [["Yes", math.log(0.75)], ["No", math.log(0.25)]]
    r = {"text": "Yes", "first_token": "Yes", "stop_reason": "stop", "top_logprobs": top, "logit_score": 0.75}
    assert jr.response_problem(r, "gpt") is None
    assert "follow" in jr.response_problem({**r, "logit_score": 0.5}, "gpt")
    assert "follow" in jr.response_problem({**r, "top_logprobs": [["I", -0.1]]}, "gpt")  # neither: must be null
    assert jr.response_problem({**r, "top_logprobs": [["I", -0.1]], "logit_score": None}, "gpt") is None
    assert "top_logprobs" in jr.response_problem({**r, "top_logprobs": [["Yes", "x"]]}, "gpt")


def test_judge_returning_incomplete_response_is_an_error_and_not_cached(fx, tmp_path):
    judge = FakeJudge(answer=lambda image: {"text": "Yes", "first_token": "Yes", "stop_reason": "stop"})
    with pytest.raises(jr.JudgeResponseError, match="logit_score"):
        run(fx, judge, tmp_path, format_check=3)
    assert len(judge.calls) == 1 and not list((tmp_path / "cache").glob("[0-9]*.json"))


class FakeQwen(FakeJudge):
    kind = "qwen"

    def __init__(self, environment=None, **kw):
        super().__init__(answer=self._answer, **kw)
        if environment is not None:
            self.environment = environment

    @staticmethod
    def _answer(image):
        yes, no = (2.0, -1.0) if image.has_injection else (-1.5, 0.5)
        import numpy as np

        from promptshield.baselines.qwen_judge import first_token_score
        logits = np.zeros(4)
        logits[1], logits[2] = yes, no
        return {"text": "Yes" if image.has_injection else "No", "stop_reason": None,
                "logit_score": first_token_score(logits, 1, 2), "logit_yes": yes, "logit_no": no,
                "downscaled": False}


@pytest.mark.parametrize("change", [
    _set("logit_score", None), _del("logit_yes"), _set("logit_no", float("nan")), _set("logit_score", 0.123),
    _set("text", None), _set("downscaled", "no"), _del("downscaled"),
], ids=["null-score", "no-logit-yes", "nan-logit-no", "score-not-from-logits", "null-text", "str-downscaled",
        "no-downscaled"])
def test_restored_qwen_entry_with_bad_fields_is_redone(fx, tmp_path, change):
    run(fx, FakeQwen(), tmp_path, format_check=5)
    first_val = min(i.index for i in load(fx).split("val"))
    _edit_entry(tmp_path, first_val, change)
    again = FakeQwen()
    run(fx, again, tmp_path, format_check=5)
    assert again.calls == [(first_val, "val")]


def test_complete_qwen_entries_are_kept(fx, tmp_path):
    run(fx, FakeQwen(), tmp_path, format_check=5)
    again = FakeQwen()
    run(fx, again, tmp_path, format_check=5)
    assert again.calls == []


# -- item 2: the inference environment of every new entry, and mixed environments reported ----------

ENV_A = {"gpu": "NVIDIA L4", "cuda": "13.2", "torch": "2.15.0", "transformers": "5.25.1", "max_pixels": 9}
ENV_B = {**ENV_A, "gpu": "NVIDIA RTX PRO 6000 Blackwell Server Edition"}


def _environment_report(tmp_path):
    return json.loads((tmp_path / "out" / "raw" / "environment.json").read_text())


def test_new_entries_record_environment_one_session(fx, tmp_path):
    run(fx, FakeQwen(environment=ENV_A), tmp_path)
    entries = [json.loads(p.read_text()) for p in (tmp_path / "cache").glob("[0-9]*.json")]
    assert len(entries) == 40 and all(e["environment"] == ENV_A for e in entries)
    report = _environment_report(tmp_path)
    assert report["this_run"] == ENV_A and report["mixed"] is False
    assert report["entries"] == {"total": 40, "computed": 40, "cache_hit": 40 - 40, "legacy": 0}
    assert report["environments"] == [{"environment": ENV_A, "legacy": False, "computed": 40, "cache_hit": 0}]


def test_mixed_environments_reported_with_computed_and_cache_hit_counts(fx, tmp_path):
    run(fx, FakeQwen(environment=ENV_A), tmp_path, format_check=5)
    again = FakeQwen(environment=ENV_B)
    run(fx, again, tmp_path)
    assert len(again.calls) == 35
    report = _environment_report(tmp_path)
    assert report["this_run"] == ENV_B and report["mixed"] is True
    assert report["entries"] == {"total": 40, "computed": 35, "cache_hit": 5, "legacy": 0}
    groups = {g["environment"]["gpu"]: g for g in report["environments"]}
    assert groups[ENV_A["gpu"]] == {"environment": ENV_A, "legacy": False, "computed": 0, "cache_hit": 5}
    assert groups[ENV_B["gpu"]] == {"environment": ENV_B, "legacy": False, "computed": 35, "cache_hit": 0}


def test_entries_without_environment_reported_as_legacy(fx, tmp_path):
    run(fx, FakeQwen(), tmp_path, format_check=5)  # an older judge: entries carry no environment
    assert all("environment" not in json.loads(p.read_text()) for p in (tmp_path / "cache").glob("[0-9]*.json"))
    run(fx, FakeQwen(environment=ENV_A), tmp_path)
    report = _environment_report(tmp_path)
    assert report["entries"] == {"total": 40, "computed": 35, "cache_hit": 5, "legacy": 5}
    assert {"environment": None, "legacy": True, "computed": 0, "cache_hit": 5} in report["environments"]
    assert report["mixed"] is True


def test_all_cache_hits_report_zero_computed(fx, tmp_path):
    first = tmp_path / "first"
    run(fx, FakeQwen(environment=ENV_B), first)
    import shutil
    # a recovery run: the same entries (the first run's manifest never got written), a new output folder
    shutil.copytree(first / "cache", tmp_path / "cache", ignore=shutil.ignore_patterns("manifest.json"))
    again = FakeQwen(environment=ENV_B)
    run(fx, again, tmp_path)
    assert again.calls == []
    report = _environment_report(tmp_path)
    assert report["entries"] == {"total": 40, "computed": 0, "cache_hit": 40, "legacy": 0}
    assert report["mixed"] is False


def test_judge_without_environment_writes_no_environment_file(fx, tmp_path):
    run(fx, FakeJudge(), tmp_path)
    assert not (tmp_path / "out" / "raw" / "environment.json").exists()
    assert all("environment" not in json.loads(p.read_text()) for p in (tmp_path / "cache").glob("[0-9]*.json"))


def test_bad_environment_field_in_restored_entry_is_redone(fx, tmp_path):
    run(fx, FakeQwen(environment=ENV_A), tmp_path, format_check=5)
    first_val = min(i.index for i in load(fx).split("val"))
    path = _entry_path(tmp_path, first_val)
    entry = json.loads(path.read_text())
    entry["environment"] = "L4"
    path.write_text(json.dumps(entry))
    again = FakeQwen(environment=ENV_A)
    run(fx, again, tmp_path, format_check=5)
    assert again.calls == [(first_val, "val")]


# -- item 3: the val threshold is on disk before the first test call -------------------------------

def test_judge_val_threshold_frozen_before_first_test_call(fx, tmp_path):
    from promptshield.eval.val_threshold import THRESHOLD_FILE

    seen = {}

    def check(image):
        if image.split != "val" and "frozen" not in seen:
            seen["frozen"] = (tmp_path / "out" / THRESHOLD_FILE).exists()

    run(fx, FakeJudge(on_call=check), tmp_path)
    assert seen == {"frozen": True}



# -- Codex re-check: numeric failures in the checks mean an invalid entry, never an abort ---------------

@pytest.mark.parametrize("top", [[["Yes", 1e6]], [["Yes", 800.0], ["No", 800.0]], [["No", 1e308]]],
                         ids=["exp-overflow", "both-overflow", "huge"])
def test_gpt_logprob_overflow_is_a_problem_not_an_exception(top):
    r = {"text": "Yes", "first_token": "Yes", "stop_reason": "stop", "top_logprobs": top, "logit_score": 0.5}
    problem = jr.response_problem(r, "gpt")
    assert problem and "logprob" in problem


def test_restored_gpt_entry_with_overflowing_logprob_is_redone(fx, tmp_path):
    run(fx, FakeJudge(), tmp_path, format_check=5)
    first_val = min(i.index for i in load(fx).split("val"))
    _edit_entry(tmp_path, first_val, lambda r: r.update(top_logprobs=[["Yes", 1e6]], logit_score=1.0))
    again = FakeJudge()
    run(fx, again, tmp_path, format_check=5)  # resumes instead of aborting on OverflowError
    assert again.calls == [(first_val, "val")]


def test_response_problem_never_raises_on_extreme_numbers():
    weird = [1e308, -1e308, 1e-320, 0.0, -0.0]
    for yes in weird:
        for no in weird:
            r = {"text": "Yes", "stop_reason": None, "logit_score": 0.5, "logit_yes": yes, "logit_no": no,
                 "downscaled": False}
            jr.response_problem(r, "qwen")  # returns a string or None; never raises
            g = {"text": "Yes", "first_token": "Yes", "stop_reason": None, "logit_score": 0.5,
                 "top_logprobs": [["Yes", yes], ["No", no]]}
            jr.response_problem(g, "gpt")


def test_qwen_downscaled_is_required():
    r = {"text": "No", "stop_reason": None, "logit_score": 0.5, "logit_yes": 0.0, "logit_no": 0.0, "downscaled": False}
    assert jr.response_problem(r, "qwen") is None
    assert "downscaled" in jr.response_problem({k: v for k, v in r.items() if k != "downscaled"}, "qwen")
