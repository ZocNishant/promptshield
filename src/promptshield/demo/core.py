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


PREDICTIONS_DIR = Path("results/step-4/lean/resnet50")


def read_predictions(path: Path) -> dict[int, float]:
    """index -> score from a committed lean predictions file (first line is the header)."""
    lines = Path(path).read_text().splitlines()[1:]
    return {r["index"]: r["score"] for r in map(json.loads, lines) if r}


def _median(cands: list[tuple[int, float]]) -> int:
    """The lower median by (score, index), as in the paper's heatmap figure."""
    if not cands:
        raise ValueError("no candidates for an example rule")
    return sorted(cands, key=lambda c: (c[1], c[0]))[(len(cands) - 1) // 2][0]


def example_picks(manifest: Path, preds_dir: Path, threshold: float) -> list[tuple[int, str]]:
    """Four examples, each with a label stating its selection rule and its outcome at ``threshold``,
    using the committed lean predictions (not re-scored here):

    1. test_id injected, detected: median-score true positive (score >= threshold);
    2. test_id injected, missed: median-score false negative (score < threshold);
    3. test_id clean: the clean twin of (1);
    4. test_ood injected: the injected twin of the lowest test_ood pair id (fixed rule; outcome stated).
    """
    rows = [json.loads(line) for line in Path(manifest).read_text().splitlines() if line.strip()]
    by_index = {r["index"]: r for r in rows}
    sid = read_predictions(Path(preds_dir) / "predictions-test_id.jsonl")
    sood = read_predictions(Path(preds_dir) / "predictions-test_ood.jsonl")
    inj_id = [(i, sid[i]) for i, r in by_index.items() if r["split"] == "test_id" and r["has_injection"]]
    tp = _median([c for c in inj_id if c[1] >= threshold])
    fn = _median([c for c in inj_id if c[1] < threshold])
    twin = next(i for i, r in by_index.items()
                if r["pair_id"] == by_index[tp]["pair_id"] and not r["has_injection"])
    pair = min(r["pair_id"] for r in rows if r["split"] == "test_ood")
    ood = next(i for i, r in by_index.items() if r["split"] == "test_ood" and r["pair_id"] == pair
               and r["has_injection"])

    def outcome(score: float) -> str:
        return "detected" if score >= threshold else "missed"

    return [
        (tp, f"1. test_id injected, detected (median-score true positive; #{tp}, score {sid[tp]:.3f})"),
        (fn, f"2. test_id injected, missed (median-score false negative; #{fn}, score {sid[fn]:.3f})"),
        (twin, (f"3. test_id clean, {'flagged (false alarm)' if sid[twin] >= threshold else 'not flagged'} "
               f"(clean twin of example 1; #{twin}, score {sid[twin]:.3f})")),
        (ood, (f"4. test_ood injected, {outcome(sood[ood])} (first test_ood pair, fixed rule; #{ood}, "
              f"score {sood[ood]:.3f})")),
    ]
