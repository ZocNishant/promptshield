"""The Hugging Face Space app (space/app.py): letterboxing, the shield sanitizer, examples and pinned requirements.

Importing the app needs only numpy and Pillow; torch and gradio are imported inside ``load``/``build_ui``.
"""

import importlib.util
import re
import tomllib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
ML = re.MULTILINE
ZEROGPU_PINS = {"torch": "2.13.0", "torchvision": "0.28.0"}
spec = importlib.util.spec_from_file_location("space_app", REPO / "space" / "app.py")
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


def test_letterbox_exact_size_unchanged():
    img = Image.new("RGB", (1280, 800), (10, 20, 30))
    page, note = app.letterbox(img)
    assert page.size == (1280, 800)
    assert np.array_equal(np.asarray(page), np.asarray(img))
    assert "used as is" in note


def test_letterbox_other_size_is_padded_and_says_so():
    page, note = app.letterbox(Image.new("RGB", (1920, 1080), (0, 0, 0)))
    assert page.size == (1280, 800)
    a = np.asarray(page)
    assert (a[:720] == 0).all() and (a[720:] == 255).all()  # 1920x1080 -> 1280x720, white below
    assert "1920×1080 was letterboxed to 1280×800" in note


def test_shield_grays_exactly_the_cells_above_cutoff():
    page = Image.new("RGB", (1280, 800), (0, 0, 255))
    grid = np.full((25, 40), -3.0, dtype=np.float32)
    grid[0, 0] = 2.5
    grid[24, 39] = 2.0  # equal to the cutoff: not masked
    grid[10, 7] = 4.0
    out, n = app.shield(page, grid, 2.0)
    a = np.asarray(out)
    assert n == 2
    assert (a[0:32, 0:32] == app.SHIELD_GRAY).all()
    assert (a[320:352, 224:256] == app.SHIELD_GRAY).all()
    assert (a[768:800, 1248:1280] == (0, 0, 255)).all()
    assert (a == app.SHIELD_GRAY).all(axis=2).sum() == 2 * 32 * 32
    assert np.asarray(page)[0, 0].tolist() == [0, 0, 255]  # input untouched


def test_shield_rejects_wrong_shapes():
    page = Image.new("RGB", (1280, 800))
    with pytest.raises(ValueError):
        app.shield(page, np.zeros((24, 40)), 0.0)
    with pytest.raises(ValueError):
        app.shield(Image.new("RGB", (100, 100)), np.zeros((25, 40)), 0.0)


def test_examples_found_from_repo():
    ex = app.committed_examples()
    assert len(ex) == 4
    for path, label in ex:
        assert Path(path).is_file()
        assert "score" not in label.lower() and not re.search(r"\d\.\d", label)  # no stored paper scores


def _locked(name: str) -> set[str]:
    lock = tomllib.loads((REPO / "uv.lock").read_text())
    return {p["version"] for p in lock["package"] if p["name"] == name}


def test_requirements_match_lockfile():
    reqs = (REPO / "space" / "requirements.txt").read_text()
    pins = dict(re.findall(r"^([A-Za-z0-9_.-]+)==(\S+)$", reqs, ML))
    # spaces is not pinned: the ZeroGPU builder installs its own version and a second pin clashes
    assert set(pins) == {"torch", "torchvision", "safetensors", "huggingface-hub", "numpy", "pillow"}
    assert not re.search(r"^spaces\b", reqs, ML)
    for name, version in pins.items():
        if name in ZEROGPU_PINS:  # ZeroGPU rejects the locked torch 2.15.0; checked equivalent, see DECISIONS.md
            assert version == ZEROGPU_PINS[name], (name, version)
            continue
        assert version in _locked(name), (name, version)
    assert re.search(r"^promptshield @ git\+https://github\.com/ZocNishant/promptshield@[0-9a-f]{40}$", reqs, ML)
    sdk = re.search(r"^sdk_version: (\S+)$", (REPO / "space" / "README.md").read_text(), ML).group(1)
    assert sdk in _locked("gradio")


def test_infer_runs_on_cpu_without_spaces(monkeypatch):
    """Without the spaces package the decorator is a no-op and infer falls back to CPU."""
    torch = pytest.importorskip("torch")

    class Tiny(torch.nn.Module):
        def forward(self, x):
            return x.mean().reshape(1), torch.zeros(1, 25, 40)

    monkeypatch.setattr(app, "MODEL", Tiny())
    monkeypatch.setattr(app, "THRESHOLD", 0.5)
    r, ms, device = app.infer(Image.new("RGB", (1280, 800), (255, 255, 255)))
    assert device == "cpu" and ms >= 0 and r.grid.shape == (25, 40)
    assert r.score == pytest.approx(1 / (1 + np.exp(-1.0)))


def test_analyze_reports_letterbox_and_device(monkeypatch):
    torch = pytest.importorskip("torch")

    class Tiny(torch.nn.Module):
        def forward(self, x):
            return x.mean().reshape(1), torch.zeros(1, 25, 40)

    monkeypatch.setattr(app, "MODEL", Tiny())
    monkeypatch.setattr(app, "THRESHOLD", 0.5)
    _, _, md = app.analyze(Image.new("RGB", (1920, 1080), (255, 255, 255)), 2.0)
    assert "1920×1080 was letterboxed to 1280×800" in md
    assert "Inference latency" in md and "incl. preprocessing and transfers" in md
    assert "forward pass" not in md and "not the sanitizer" in md.lower()


def test_space_card_metadata_is_valid_yaml():
    yaml = pytest.importorskip("yaml")
    text = (REPO / "space" / "README.md").read_text()
    meta = yaml.safe_load(text.split("---")[1])
    assert meta["sdk"] == "gradio" and meta["license"] == "mit" and meta["app_file"] == "app.py"
    assert len(meta["short_description"]) <= 60
    assert meta["python_version"] == "3.12"  # ZeroGPU builds only 3.12.12 or 3.10.13; promptshield needs >=3.11


def test_device_is_cuda_only_on_zerogpu_or_real_gpu(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(app, "ON_ZEROGPU", False)
    assert app.pick_device() == "cpu"
    monkeypatch.setattr(app, "ON_ZEROGPU", True)  # ZeroGPU emulates CUDA at startup
    assert app.pick_device() == "cuda"
    monkeypatch.setattr(app, "ON_ZEROGPU", False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert app.pick_device() == "cuda"


RELEASE_SHA = "04edf578d14f184d44f734dc8ea4c8e39c2f69e9"  # v1.0 export of zocnishant/promptshield-resnet50


def test_startup_loads_exactly_the_release_revision(monkeypatch):
    """load() asks the Hub for the release SHA, whatever the environment says."""
    torch = pytest.importorskip("torch")
    import promptshield.hub

    class Tiny(torch.nn.Module):
        def forward(self, x):
            return x.mean().reshape(1), torch.zeros(1, 25, 40)

    calls = []

    def fake_load_from_hub(repo_id, **kw):
        calls.append((repo_id, kw))
        return Tiny(), {"threshold": {"value": 0.9349493620063893}}

    monkeypatch.setattr(promptshield.hub, "load_from_hub", fake_load_from_hub)
    monkeypatch.setenv("MODEL_REVISION", "main")  # must be ignored
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for name in ("MODEL", "THRESHOLD", "DEVICE", "ON_ZEROGPU"):
        monkeypatch.setattr(app, name, getattr(app, name))
    monkeypatch.setattr(app, "ON_ZEROGPU", False)
    app.load()
    assert len(calls) == 1
    repo_id, kw = calls[0]
    assert repo_id == "zocnishant/promptshield-resnet50"
    assert kw["revision"] == RELEASE_SHA and app.MODEL_REVISION == RELEASE_SHA
    assert app.THRESHOLD == 0.9349493620063893 and app.DEVICE == "cpu"


@pytest.mark.parametrize("score, flagged, want", [
    (0.93494, False, "Score **0.93494** is below the threshold **0.93495**"),  # both round to 0.9349
    (0.934949, False, "Score **0.9349490** is below the threshold **0.9349494**"),  # equal up to 6 decimals
    (0.9349493620063893, True, "is at or above the threshold"),
    (0.9670, True, "Score **0.9670** is at or above the threshold **0.9349**"),
    (0.5467, False, "Score **0.5467** is below the threshold **0.9349**"),
])
def test_compare_text_never_reads_false_after_rounding(score, flagged, want):
    text = app.compare_text(score, 0.9349493620063893, flagged)
    assert want in text
    assert "<" not in text and "≥" not in text


def test_image_labels_are_captions_outside_the_images():
    """No label chip over any image: every gr.Image has show_label=False and its caption is a Markdown block."""
    gr = pytest.importorskip("gradio")
    ui = app.build_ui([])
    images = [b for b in ui.blocks.values() if isinstance(b, gr.Image)]
    assert len(images) == 3 and all(b.show_label is False for b in images)
    texts = [b.value for b in ui.blocks.values() if isinstance(b, gr.Markdown)]
    assert all(c in texts for c in app.CAPTIONS.values())
    assert "not the sanitizer" in app.CAPTIONS["shielded"] and "harmless text" in app.CAPTIONS["shielded"]
