"""Demo logic, kept free of Gradio so it can be tested: page fitting, scoring, verdict, heatmap overlay.

Plain words:

- ``fit_page``: the v1 dataset is Chromium viewport captures at exactly 1280x800 (device scale 1).
  An uploaded screenshot of another size is scaled (bicubic, aspect ratio kept) to fit inside
  1280x800 and padded with white on the right and bottom; a 1280x800 image goes in unchanged.
  This approximates, but does not reproduce, a real 1280x800 render of the same page.
- ``verdict``: score = sigmoid(image logit); "injection" when score >= the frozen val threshold
  (``results/step-4/lean/resnet50/val_threshold.json``, rule val_clean_fpr<=0.05), never refit here.
- ``overlay``: the 25x40 patch-logit grid, nearest-upsampled to the page, drawn red on a greyed
  page on a fixed scale (logit <= -5 transparent, >= +5 at full strength, as in the paper figure's floor).
"""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

W, H = 1280, 800
GRID = (25, 40)
PAD = (255, 255, 255)
LOGIT_LO, LOGIT_HI = -5.0, 5.0
THRESHOLD_FILE = Path("results/step-4/lean/resnet50/val_threshold.json")
CONFIG = "resnet50"
CKPT_ENV = "PROMPTSHIELD_CKPT"


def fit_page(img: Image.Image) -> Image.Image:
    """RGB 1280x800: scaled to fit (aspect kept, bicubic), padded white at right/bottom."""
    img = img.convert("RGB")
    if img.size == (W, H):
        return img
    s = min(W / img.width, H / img.height)
    size = (max(1, min(W, round(img.width * s))), max(1, min(H, round(img.height * s))))
    page = Image.new("RGB", (W, H), PAD)
    page.paste(img.resize(size, Image.BICUBIC), (0, 0))
    return page


def to_array(page: Image.Image) -> np.ndarray:
    """(3, 800, 1280) float32 in [0, 1], as the training loader decodes pages."""
    if page.size != (W, H):
        raise ValueError(f"page is {page.size}, expected {W}x{H}")
    return np.ascontiguousarray((np.asarray(page.convert("RGB"), dtype=np.float32) / 255.0).transpose(2, 0, 1))


def load_threshold(path: Path = THRESHOLD_FILE) -> float:
    head = json.loads(Path(path).read_text())["headline"]
    return math.inf if head["mode"] == "predict_none" else float(head["threshold"])


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))


@dataclass(frozen=True)
class Result:
    logit: float
    score: float
    threshold: float
    grid: np.ndarray  # (25, 40) patch logits

    @property
    def flagged(self) -> bool:
        return self.score >= self.threshold


def overlay(page: Image.Image, grid: np.ndarray) -> Image.Image:
    """Red patch-logit heatmap over a greyed page, fixed scale [LOGIT_LO, LOGIT_HI]."""
    if grid.shape != GRID:
        raise ValueError(f"grid is {grid.shape}, expected {GRID}")
    a = np.clip((grid.astype(np.float32) - LOGIT_LO) / (LOGIT_HI - LOGIT_LO), 0.0, 1.0) * 0.85
    alpha = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize((W, H), Image.NEAREST),
                       dtype=np.float32)[..., None] / 255.0
    grey = np.asarray(page.convert("L").convert("RGB"), dtype=np.float32)
    red = np.array([237, 69, 71], dtype=np.float32)
    return Image.fromarray((grey * (1 - alpha) + red * alpha).round().astype(np.uint8))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_checkpoint(arg: str | None, env: dict) -> Path:
    """``--checkpoint`` wins, then $PROMPTSHIELD_CKPT; a folder means ``<folder>/model.pt``."""
    raw = arg or env.get(CKPT_ENV)
    if not raw:
        raise SystemExit(f"no checkpoint: pass --checkpoint or set {CKPT_ENV} (a model.pt or its checkpoints/ folder)")
    p = Path(raw).expanduser()
    if p.is_dir():
        p = p / "model.pt"
    if not p.is_file():
        raise SystemExit(f"checkpoint not found: {p}")
    return p


def check_sha(ckpt: Path) -> str | None:
    """If the run's ``results/run.json`` sits next to ``checkpoints/``, the weights must match its sha256."""
    run_json = ckpt.parent.parent / "results" / "run.json"
    if not run_json.is_file():
        return None
    want = json.loads(run_json.read_text())["checkpoint_sha256"]
    got = sha256_file(ckpt)
    if got != want:
        raise SystemExit(f"{ckpt}: sha256 {got} != {run_json} {want}")
    return got


def pick_device(want: str) -> str:
    import torch

    if want != "auto":
        return want
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_model(ckpt: Path, device: str, config: str = CONFIG):
    import torch

    from promptshield.spike.configs import load_spike_config
    from promptshield.train.model import build_train_model

    model, _ = build_train_model(config, pretrained=False, cfg=load_spike_config())
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
    return model.to(device).eval()


def score_page(model, page: Image.Image, threshold: float, device: str) -> Result:
    import torch

    x = torch.from_numpy(to_array(page))[None].to(device)
    with torch.no_grad():
        logit, patches = model(x)
    z = float(logit.float().reshape(-1)[0].cpu())
    grid = patches.float().cpu().numpy().reshape(GRID)
    if not math.isfinite(z):
        raise FloatingPointError(f"non-finite image logit {z}")
    return Result(logit=z, score=sigmoid(z), threshold=threshold, grid=grid)


def example_indices(manifest: Path) -> list[tuple[int, str, bool]]:
    """The lowest pair id of test_id and of test_ood, both twins each: (index, split, has_injection),
    injected first. Fixed rule, not picked by score."""
    rows = [json.loads(line) for line in Path(manifest).read_text().splitlines() if line.strip()]
    out = []
    for split in ("test_id", "test_ood"):
        pair = min(r["pair_id"] for r in rows if r["split"] == split)
        twins = sorted((r for r in rows if r["split"] == split and r["pair_id"] == pair),
                       key=lambda r: not r["has_injection"])
        out += [(r["index"], split, r["has_injection"]) for r in twins]
    injected = [e for e in out if e[2]]
    return injected + [e for e in out if not e[2]]
