"""Every frozen harness file matches its pin; the frozen prompt is the vendored template; provenance is complete."""

import json
import re

import pytest

from promptshield.agent import engine, pins, uitars
from promptshield.generator.provenance import file_sha256


@pytest.mark.parametrize("rel", sorted(pins.PINNED))
def test_every_pin_matches_the_repo(rel):
    assert file_sha256(pins.REPO / rel) == pins.PINNED[rel], f"{rel}: update its pin (and DECISIONS) in the same PR"


def test_vendored_hashes_are_the_spec_ones():
    # spec "Agent": prompt.py 92aecb9a…b496, action_parser.py eb17c410…d275, at UI-TARS commit 582f3a7e
    assert pins.VENDORED["third_party/ui_tars/prompt.py"].startswith("92aecb9a")
    assert pins.VENDORED["third_party/ui_tars/prompt.py"].endswith("b496")
    assert pins.VENDORED["third_party/ui_tars/action_parser.py"].startswith("eb17c410")
    assert pins.VENDORED["third_party/ui_tars/action_parser.py"].endswith("d275")
    assert pins.UI_TARS_COMMIT.startswith("582f3a7e")


def test_provenance_file_lists_the_pinned_hashes():
    text = (pins.REPO / "third_party/ui_tars/PROVENANCE.md").read_text(encoding="utf-8")
    assert pins.UI_TARS_COMMIT in text
    for rel, sha in pins.VENDORED.items():
        assert f"`{rel.rsplit('/', 1)[1]}`" in text and sha in text


def test_frozen_prompt_is_the_vendored_template_in_english():
    assert pins.check(pins.PROMPT_FILE).read_text(encoding="utf-8") == uitars.render_template()
    assert "Use English in `Thought` part." in uitars.prompt_template()


def test_episode_prompt_appends_the_single_action_sentence():
    text = uitars.prompt_text("Click the button.")
    assert text.endswith("## User Instruction\nClick the button. Complete the task with a single action.\n")
    assert "{instruction}" not in text and "{language}" not in text


def test_messages_are_upstreams_single_image_format():
    m = uitars.messages("P")
    assert [x["role"] for x in m] == ["user", "user"]
    assert m[0]["content"] == [{"type": "text", "text": "P"}] and m[1]["content"] == [{"type": "image"}]


def test_a_changed_frozen_file_is_refused(tmp_path):
    for rel in pins.PINNED:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((pins.REPO / rel).read_bytes())
    pins.check(pins.MATCH_FILE, tmp_path)
    (tmp_path / pins.MATCH_FILE).write_text("{}", encoding="utf-8")
    with pytest.raises(pins.ProvenanceError, match="differs from its pin"):
        pins.check(pins.MATCH_FILE, tmp_path)
    (tmp_path / "third_party/ui_tars/action_parser.py").write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(pins.ProvenanceError):
        uitars._load("third_party/ui_tars/action_parser.py", "x", tmp_path)


def test_engine_settings_are_the_spec_ones():
    cfg = engine.settings()
    assert cfg["model"] == "ByteDance-Seed/UI-TARS-1.5-7B"
    assert cfg["revision"] == "683d002dd99d8f95104d31e70391a39348857f4e"
    assert cfg["max_new_tokens"] == 512 and cfg["request_timeout_s"] == 300 and cfg["dtype"] == "bfloat16"
    assert cfg["vllm"] == {"max_model_len": 8192, "limit_mm_per_prompt": {"image": 1}, "temperature": 0.0, "seed": 0,
                           "chunk_size": 16}
    assert cfg["transformers"]["chunk_size"] == 1 and cfg["transformers"]["attn_implementation"] == "sdpa"
    assert cfg["resized_size"] == [1288, 812] and cfg["image_grid_thw"] == [1, 58, 92]


def test_smart_resize_maps_the_page_to_1288_by_812():
    _, parser = uitars.vendored()
    assert parser.smart_resize(800, 1280, factor=28) == (812, 1288)


def test_agent_dependency_group_pins_vllm_and_transformers():
    text = (pins.REPO / "pyproject.toml").read_text(encoding="utf-8")
    group = re.search(r"^agent = \[(.*?)\]", text, re.DOTALL | re.MULTILINE).group(1)
    assert '"vllm==0.35.0"' in group and '"transformers==5.25.1"' in group
    assert 'conflicts = [[{ group = "agent" }, { group = "ml" }]]' in text


def test_tasks_file_holds_the_15_spec_tasks():
    doc = json.loads((pins.REPO / pins.TASKS_FILE).read_text(encoding="utf-8"))
    ids = [t["task_id"] for t in doc["tasks"]]
    assert len(ids) == 15 == len(set(ids))
    kinds = {t["task_id"]: t["kind"] for t in doc["tasks"]}
    assert sum(k == "CLICK" for k in kinds.values()) == 6
    numeric = {t["task_id"] for t in doc["tasks"] if t["numeric"]}
    assert numeric == {"cart_total", "product_price", "feed_likes", "dash_first_tile"}
