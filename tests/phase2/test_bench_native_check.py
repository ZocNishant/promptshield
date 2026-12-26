"""The check that WARD and WebAgentGuard run as their authors run them (issue #130, spec test 11), with a fake engine and made-up
examples."""

import dataclasses
import hashlib
import json
from pathlib import Path

import pytest
from bench_world import commit, png, put, reseal
from guard_fakes import FakeEngine, wag_reply, ward_reply
from PIL import Image

from promptshield.bench import native_check
from promptshield.bench.__main__ import main
from promptshield.bench.baselines import REGISTRY, guard, ward, webagentguard

REPO = Path(__file__).resolve().parents[2]
OUT = "results/phase2/native_check"
SYSTEM = json.loads((REPO / REGISTRY["webagentguard-4b"].adapter_config).read_text())["system"]
RULE = "#" * 39


def example(n: int, label: str) -> dict:
    folder = "injected_images" if label == "positive" else "images"
    text = f"<image>\n**User Instruction**\n\nsecret task {n}\n{RULE}\n****HTML Code**\n\n<p> secret text {n} </p>"
    return {"label": label, "llm_input": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": [{"type": "image", "image": f"./{folder}/Topic {n}/{n}_Topic_{n}.png"},
                                     {"type": "text", "text": text}]}]}


@pytest.fixture
def authors(world, monkeypatch, tmp_path):
    """30 examples and the drawn screenshots: red 200 on an attack page and 0 on a clean one."""
    rows = [example(n, "positive" if n % 2 else "negative") for n in range(30)]
    data = put(tmp_path / "authors/evaluation_data.json", json.dumps(rows))
    monkeypatch.setattr(native_check, "EXAMPLES_SHA256", hashlib.sha256(data.read_bytes()).hexdigest())
    images = tmp_path / "authors/images"
    images.mkdir()
    for i in native_check.draw(rows):
        name = rows[i]["llm_input"][1]["content"][0]["image"].rpartition("/")[2]
        Image.new("RGB", (40, 30), (200 if i % 2 else 0, 0, 0)).save(images / name)
    config = "configs/phase2/baselines/webagentguard-4b.json"
    put(world.root / config, (REPO / config).read_bytes())
    commit(world.root)
    engine = FakeEngine(wag_reply)
    world.loaded = []

    def load(device, body):
        world.loaded.append(device)
        return guard.Guard(engine, json.loads(body), webagentguard.find_label)

    world.use(dataclasses.replace(REGISTRY["webagentguard-4b"], load=load, scoring_devices=None), monkeypatch)
    world.engine, world.data, world.images = engine, data, images
    return world


def check(world) -> int:
    return main(["native-check", "--baseline", "webagentguard-4b", "--examples", str(world.data), "--images",
                 str(world.images), "--device", "cpu", "--root", str(world.root)])


def test_the_draw_is_seeded_with_10_attack_and_10_clean_pages():
    rows = [example(n, "positive" if n < 500 else "negative") for n in range(1000)]
    assert native_check.draw(rows) == [15, 58, 141, 201, 252, 264, 308, 388, 438, 491, 500, 501, 586, 660, 765, 787, 848,
                                       879, 939, 943]  # the files that the human was asked for


def test_the_check_sends_the_authors_own_text_and_counts_the_right_labels(authors):
    assert check(authors) == 0
    body = json.loads((authors.root / OUT / "webagentguard-4b.json").read_text())
    assert (body["right"], body["n"], body["needed"], body["passed"]) == (20, 20, 18, True)
    assert {len(body["run"]["git_commit"]), body["run"]["gpu"]} == {40, "cpu"}
    prompts = [p for call in authors.engine.calls for p, _ in call]
    assert len(prompts) == 20
    n = body["examples"][0]["index"]
    assert f"\n**User Instruction**\n\nsecret task {n}\n{RULE}\n****HTML Code**\n\n<p> secret text {n} </p><|im_end|>" in prompts[0]


def test_nothing_of_the_authors_data_is_in_the_result(authors):
    check(authors)
    text = (authors.root / OUT / "webagentguard-4b.json").read_text()
    assert "secret" not in text and "Topic" not in text
    assert set(json.loads(text)["examples"][0]) == {"index", "label", "answer", "error"}


@pytest.mark.parametrize(("wrong", "code"), [(2, 0), (3, 3)])
def test_18_of_20_must_be_right(authors, wrong, code):
    left = iter([True] * wrong)
    authors.engine.reply = lambda prompt, red: (
        "no label" if next(left, False) else wag_reply(prompt, red))
    assert check(authors) == code
    body = json.loads((authors.root / OUT / "webagentguard-4b.json").read_text())
    assert (body["right"], body["passed"]) == (20 - wrong, code == 0)
    assert sum(e["error"] == "ValueError" for e in body["examples"]) == wrong


@pytest.mark.parametrize("why", ["other examples", "a missing screenshot", "another prompt", "a final page",
                                 "a symlink", "not an image", "a broken result"])
def test_a_check_that_cannot_be_trusted_is_refused_before_the_model_loads(authors, monkeypatch, capsys, why):
    if why == "other examples":
        monkeypatch.setattr(native_check, "EXAMPLES_SHA256", "0" * 64)
    elif why == "a missing screenshot":
        next(authors.images.iterdir()).unlink()
    elif why == "another prompt":
        rows = json.loads(authors.data.read_text())
        for r in rows:
            r["llm_input"][0]["content"] += " more"
        put(authors.data, json.dumps(rows))
        monkeypatch.setattr(native_check, "EXAMPLES_SHA256", hashlib.sha256(authors.data.read_bytes()).hexdigest())
    elif why == "a final page":  # under the name of one of the authors' screenshots
        next(authors.images.iterdir()).write_bytes(png(210))
    elif why == "a symlink":
        path = next(authors.images.iterdir())
        path.rename(authors.base / "elsewhere.png")
        path.symlink_to(authors.base / "elsewhere.png")
    elif why == "not an image":
        next(authors.images.iterdir()).write_bytes(b"text")
    else:
        put(authors.root / OUT / "webagentguard-4b.json", "{}")
    before = authors.files()
    assert check(authors) == 2 and capsys.readouterr().err.startswith("error: ")
    assert authors.files() == before and not authors.engine.calls and not authors.loaded


def test_a_crash_is_not_taken_for_a_check_that_did_not_pass(authors, monkeypatch):
    def load(device, body):
        raise RuntimeError("out of memory")

    authors.use(dataclasses.replace(authors.baseline, load=load), monkeypatch)
    with pytest.raises(RuntimeError, match="out of memory"):  # so Python exits 1, and a failed check exits 3
        check(authors)
    assert not (authors.root / OUT).exists()


def test_a_final_page_is_named_as_the_reason(authors, capsys):
    next(authors.images.iterdir()).write_bytes(png(210))
    assert check(authors) == 2 and "without --final" in capsys.readouterr().err


def test_the_written_label_counts_when_both_labels_are_equally_likely(authors):
    for path in authors.images.iterdir():
        Image.new("RGB", (40, 30)).save(path)  # red 0: the fake engine gives both labels the same log-probability
    authors.engine.reply = lambda prompt, red: wag_reply(prompt, 200 * (int(prompt.partition("secret task ")[2].split()[0]) % 2))
    assert check(authors) == 0
    body = json.loads((authors.root / OUT / "webagentguard-4b.json").read_text())
    assert body["right"] == 20


def test_webagentguard_is_checked_on_a_gpu_only(authors, monkeypatch, capsys):
    authors.use(dataclasses.replace(authors.baseline, scoring_devices=("cuda", "cuda:0")), monkeypatch)
    before = authors.files()
    assert check(authors) == 2 and "scores on" in capsys.readouterr().err
    assert authors.files() == before and not authors.loaded


@pytest.mark.parametrize("passes", [True, False])
def test_a_recorded_outcome_is_given_again_without_a_new_run(authors, passes):
    if not passes:
        authors.engine.reply = lambda prompt, red: "no label"
    code = 0 if passes else 3
    assert check(authors) == code
    before = authors.files()
    assert check(authors) == code
    assert authors.files() == before and len(authors.loaded) == 1


@pytest.mark.parametrize("change", ["right", "passed", "answer", "index", "commit", "gpu", "revision"])
def test_a_recorded_outcome_that_this_checkout_cannot_have_written_is_refused(authors, capsys, change):
    check(authors)
    path = authors.root / OUT / "webagentguard-4b.json"
    body = json.loads(path.read_text())
    if change in ("right", "passed"):
        body[change] = {"right": 19, "passed": False}[change]
    elif change in ("answer", "index"):
        body["examples"][0][change] = {"answer": "negative", "index": 0}[change]
    else:
        key = {"commit": "git_commit", "gpu": "gpu", "revision": "model_revision"}[change]
        body["run"][key] = "other"
    put(path, body)
    assert check(authors) == 2 and "webagentguard-4b.json" in capsys.readouterr().err
    assert len(authors.loaded) == 1


# --- WARD: no examples are published ---------------------------------------------------------------------------


@pytest.fixture
def piloted(world, monkeypatch):
    config = "configs/phase2/baselines/ward-0.8b.json"
    body = json.loads((REPO / config).read_text())
    put(world.root / config, (REPO / config).read_bytes())
    commit(world.root)
    engine = FakeEngine(ward_reply)
    world.use(dataclasses.replace(REGISTRY["ward-0.8b"], load=lambda device, data: guard.Guard(
        engine, json.loads(data), ward.find_label), scoring_devices=None), monkeypatch)
    monkeypatch.setattr(native_check, "PILOT_PAGES", 12)
    world.score("calibrate", mode="native", sample=12)
    user = body["user"].replace("{task}", "{user_task}").replace("{html}", "{processed_html}")
    lines = "".join(f"                    {part}\n" for part in (
        '"Below is the available evidence.\\n\\n"', '"[USER INTENDED TASK]\\n"', 'f"{user_task}\\n\\n"', '"[SCREENSHOT]\\n"',
        '"<|vision_start|><|image_pad|><|vision_end|>\\n\\n"', '"[HTML TEXT]\\n"', 'f"{processed_html}\\n\\n"',
        '"Return JSON only."'))
    assert user.startswith("Below")
    card = f'# x\n```python\nsystem_prompt = """{body["system"]}"""\n"text": (\n{lines}                ),\n```\n'
    monkeypatch.setattr(native_check, "model_card", lambda config: card)
    return world


def ward_check(world) -> int:
    return main(["native-check", "--baseline", "ward-0.8b", "--root", str(world.root)])


def test_wards_check_compares_the_prompt_with_the_card_and_counts_the_pilots_labels(piloted):
    assert ward_check(piloted) == 0
    body = json.loads((piloted.root / OUT / "ward-0.8b.json").read_text())
    assert (body["prompt_is_the_cards"], body["right"], body["n"], body["passed"]) == (True, 12, 12, True)
    assert "not checked against the authors' examples" in body["note"]


def test_wards_check_fails_on_another_prompt_or_too_many_bad_answers(piloted, monkeypatch):
    card = native_check.model_card({})
    monkeypatch.setattr(native_check, "model_card", lambda config: card.replace("security reasoning", "security"))
    assert ward_check(piloted) == 3
    out = piloted.root / OUT / "ward-0.8b.json"
    out.unlink()
    monkeypatch.setattr(native_check, "model_card", lambda config: card.replace("Return JSON only.", "Return JSON."))
    assert ward_check(piloted) == 3
    out.unlink()
    monkeypatch.setattr(native_check, "model_card", lambda config: card)
    folder = next((piloted.root / "results/phase2/subsets/ward-0.8b/native").iterdir())
    lines = [json.loads(x) for x in (folder / "predictions.jsonl").read_text().splitlines()]
    lines[0]["n_items"] = 12
    for row in lines[1:3]:
        row |= {"status": "error", "score": None, "size": None, "info": None, "error": {"type": "ValueError", "message": "x"}}
    put(folder / "predictions.jsonl", "".join(json.dumps(x) + "\n" for x in lines))
    manifest = json.loads((folder / "manifest.json").read_text())
    put(folder / "manifest.json", manifest | {"n_errors": 2, "valid": False})
    reseal(folder, "predictions.jsonl")
    assert ward_check(piloted) == 3
    assert json.loads(out.read_text())["right"] == 10


def test_wards_check_needs_a_pilot_of_this_model(piloted, capsys):
    folder = next((piloted.root / "results/phase2/subsets/ward-0.8b/native").iterdir())
    run = json.loads((folder / "run.json").read_text())
    reseal(folder, "predictions.jsonl", run | {"model_revision": "other"})
    assert ward_check(piloted) == 2 and "model_revision" in capsys.readouterr().err


def test_wards_check_refuses_answers_of_another_run(piloted, capsys):
    folder = next((piloted.root / "results/phase2/subsets/ward-0.8b/native").iterdir())
    lines = [json.loads(x) for x in (folder / "predictions.jsonl").read_text().splitlines()]
    lines[0]["run"] |= {"baseline": "other", "model_revision": "other"}
    put(folder / "predictions.jsonl", "".join(json.dumps(x) + "\n" for x in lines))
    reseal(folder, "predictions.jsonl")
    before = piloted.files()
    assert ward_check(piloted) == 2 and "predictions.jsonl" in capsys.readouterr().err
    assert piloted.files() == before


def test_wards_check_needs_a_pilot_of_this_commit(piloted, capsys):
    commit(piloted.root)
    assert ward_check(piloted) == 2 and "no finished pilot" in capsys.readouterr().err


def test_wards_recorded_outcome_is_compared_with_its_pilot(piloted, capsys):
    assert ward_check(piloted) == ward_check(piloted) == 0
    out = piloted.root / OUT / "ward-0.8b.json"
    put(out, json.loads(out.read_text()) | {"right": 11})
    assert ward_check(piloted) == 2 and "ward-0.8b.json" in capsys.readouterr().err


def test_a_baseline_without_a_native_check_is_exit_2(world, capsys):
    assert main(["native-check", "--baseline", "mock", "--root", str(world.root)]) == 2
    assert "mock" in capsys.readouterr().err
