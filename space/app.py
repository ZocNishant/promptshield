"""PromptShield Hugging Face Space (Gradio, ZeroGPU): score one screenshot with the v1.0 ResNet-50 from the Hub.

Run locally from the repo root (uses your ``hf auth login`` credential while the model repo is private):

    uv sync --group ml --group demo
    uv run python space/app.py

On the Space, the token comes from the Space secret ``HF_TOKEN``; no token is ever written in code.
The model is hard-pinned to the v1.0 release commit (``MODEL_REVISION``, no override) so the Space shows
exactly what the paper reports.

ZeroGPU (as its docs ask): the model is moved to CUDA once at startup, outside ``@spaces.GPU`` (ZeroGPU
emulates CUDA there), and ``infer`` (decorated with ``@spaces.GPU``) only runs it. Without ZeroGPU and
without a real GPU (local runs, with or without the ``spaces`` package) everything stays on CPU and the
decorator is a no-op. TF32 is switched off so GPU scores stay close to fp32 CPU ones.
"""

try:  # imported before torch, as ZeroGPU requires
    import spaces
    from spaces.config import Config as _SpacesConfig

    gpu = spaces.GPU(duration=30)
    ON_ZEROGPU = bool(_SpacesConfig.zero_gpu)  # SPACES_ZERO_GPU=true on ZeroGPU Spaces
except ImportError:  # local run without the spaces package: plain CPU
    ON_ZEROGPU = False

    def gpu(fn):
        return fn

import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from promptshield.demo.core import GRID, H, W, fit_page, overlay, score_page

REPO_ID = "zocnishant/promptshield-resnet50"
# Hub commit of the v1.0 export (PR #56). Immutable on purpose: a different revision could change the threshold
# and predictions while the banner still attributes them to the paper's release.
MODEL_REVISION = "04edf578d14f184d44f734dc8ea4c8e39c2f69e9"
LOAD_DEVICE = "cpu"  # weights are read and warmed up on CPU, then moved to DEVICE
CELL = W // GRID[1]  # 32 px
SHIELD_GRAY = (128, 128, 128)
DEFAULT_CUTOFF = 2.0  # patch logit; see DECISIONS.md (HF Space)

PAPER_URL = "https://github.com/ZocNishant/promptshield/releases/download/v1.0/promptshield_paper_final.pdf"
REPO_URL = "https://github.com/ZocNishant/promptshield"
MODEL_URL = f"https://huggingface.co/{REPO_ID}"
DATASET_URL = "https://huggingface.co/datasets/zocnishant/promptshield-v1"

HERE = Path(__file__).resolve().parent
# On the Space the four pages are uploaded to examples/; in the repo they live in app/examples/.
EXAMPLE_DIRS = (HERE / "examples", HERE.parent / "app" / "examples")

BANNER = f"""
# PromptShield: visual prompt-injection detector (research demo)

> **⚠️ Research demo, not a production filter.** Trained and tested only on *synthetic* web pages.
> It detects the attack styles it was trained on only weakly (test_id AUROC **0.61**) and is
> **at chance on unseen attack styles** (test_ood AUROC 0.47). Expect misses and false alarms.
> Do not use it to protect a real agent.

[Paper (PDF)]({PAPER_URL}) · [Model]({MODEL_URL}) · [Dataset]({DATASET_URL}) · [Code]({REPO_URL})

Upload a screenshot or pick an example. The model sees a {W}×{H} page; any other size is letterboxed
(scaled to fit, aspect ratio kept, white padding at the right and bottom). **Verdict:** score =
sigmoid(image logit), flagged when score ≥ the frozen validation threshold (at most 5% of clean
validation pages flagged; never refit here). **Heatmap:** the 25×40 patch logits (one cell = {CELL}×{CELL} px).
**Shielded view:** grays out every cell whose patch logit is above the cutoff, whatever the verdict.
It is a masking illustration, **not the sanitizer**: it can also mask harmless text (see the clean example)
and can leave parts of an injection visible.
"""


def letterbox(img: Image.Image) -> tuple[Image.Image, str]:
    """(the {W}x{H} model input, a sentence saying what was done to the upload)."""
    page = fit_page(img)
    if img.size == (W, H):
        return page, f"Input {W}×{H}: used as is."
    return page, (f"Input {img.width}×{img.height} was letterboxed to {W}×{H} (scaled to fit, aspect ratio kept, "
                  "white padding right/bottom). The model was trained on exact 1280×800 renders, so text "
                  "scaled much smaller or larger than that is outside what it saw.")


def shield(page: Image.Image, grid: np.ndarray, cutoff: float) -> tuple[Image.Image, int]:
    """(page with every 32x32 cell whose patch logit > ``cutoff`` filled gray, number of cells masked)."""
    if grid.shape != GRID:
        raise ValueError(f"grid is {grid.shape}, expected {GRID}")
    if page.size != (W, H):
        raise ValueError(f"page is {page.size}, expected {W}x{H}")
    mask = grid > cutoff
    px = np.kron(mask, np.ones((CELL, CELL), dtype=bool))  # (800, 1280)
    out = np.asarray(page.convert("RGB")).copy()
    out[px] = SHIELD_GRAY
    return Image.fromarray(out), int(mask.sum())


MODEL = None  # set by load() at startup; module-level so the @spaces.GPU worker inherits it
THRESHOLD = None
DEVICE = LOAD_DEVICE


def pick_device() -> str:
    """'cuda' on ZeroGPU (emulated outside @spaces.GPU) or with a real GPU, else 'cpu'."""
    import torch

    return "cuda" if ON_ZEROGPU or torch.cuda.is_available() else "cpu"


def load():
    """(model on DEVICE, frozen threshold) from the Hub; the token is read from $HF_TOKEN if set.
    Called once at startup, before the UI launches, so the move to CUDA happens outside @spaces.GPU."""
    global MODEL, THRESHOLD, DEVICE
    import torch

    from promptshield.hub import load_from_hub

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    MODEL, config = load_from_hub(REPO_ID, revision=MODEL_REVISION, device=LOAD_DEVICE,
                                  token=os.environ.get("HF_TOKEN") or None)
    THRESHOLD = float(config["threshold"]["value"])
    score_page(MODEL, Image.new("RGB", (W, H), (255, 255, 255)), THRESHOLD, LOAD_DEVICE)  # CPU warm-up
    DEVICE = pick_device()
    MODEL = MODEL.to(DEVICE)
    print(f"loaded {REPO_ID}@{MODEL_REVISION[:12]} on {DEVICE} (ZeroGPU: {ON_ZEROGPU}); "
          f"threshold {THRESHOLD:.6f}; torch {torch.__version__}", flush=True)
    return MODEL, THRESHOLD


@gpu
def infer(page: Image.Image):
    """(Result, inference ms, device) for one 1280x800 page on DEVICE; the model is not moved here.
    The time covers the whole ``score_page`` call: image-to-tensor conversion, transfer to the device, the
    forward pass, the GPU sync and the copy back."""
    t0 = time.perf_counter()
    r = score_page(MODEL, page, THRESHOLD, DEVICE)
    return r, (time.perf_counter() - t0) * 1000, DEVICE


def committed_examples() -> list[tuple[str, str]]:
    """(path, label) for the four pages in examples.json; label = selection rule only. The stored paper scores
    are deliberately not shown, so the app never puts them next to the live scores."""
    folder = next((d for d in EXAMPLE_DIRS if (d / "examples.json").is_file()), None)
    if folder is None:
        return []
    record = json.loads((folder / "examples.json").read_text())
    return [(str(folder / e["file"]), f"{e['panel']} (test page #{e['index']})") for e in record["examples"]]


def compare_text(score: float, threshold: float, flagged: bool) -> str:
    """'Score **s** is at or above / below the threshold **t**', in words (no </≥ sign). Shows 4 decimals, or
    as many more (up to 10) as it takes for the two shown values to differ, so they never look equal while the
    full-precision verdict separates them; rounding is monotone, so differing shown values keep the true order."""
    d = 4
    while d < 10 and f"{score:.{d}f}" == f"{threshold:.{d}f}":
        d += 1
    side = "at or above" if flagged else "below"
    return f"Score **{score:.{d}f}** is {side} the threshold **{threshold:.{d}f}**"


def analyze(img: Image.Image | None, cutoff: float):
    """(heatmap, shielded view, markdown) for one upload."""
    if img is None:
        return None, None, "Upload a screenshot or pick an example."
    page, note = letterbox(img)
    r, ms, device = infer(page)
    threshold = THRESHOLD
    shielded, n = shield(page, r.grid, cutoff)
    verdict = "⚠️ **Injection flagged**" if r.flagged else "✅ **No injection flagged**"
    md = (f"### {verdict}\n\n"
          f"{compare_text(r.score, threshold, r.flagged)} "
          f"(image logit {r.logit:+.2f}; max patch logit {r.grid.max():+.2f}).\n\n"
          f"Shielded view: **{n}** of {r.grid.size} cells grayed out (patch logit > {cutoff:+.1f}). "
          "Not the sanitizer: it can also mask harmless text (see the clean example).\n\n"
          f"Inference latency: **{ms:.0f} ms** on {'GPU' if device == 'cuda' else 'CPU'} ({device}), incl. "
          f"preprocessing and transfers; excludes queueing and GPU attach time.\n\n{note}")
    return overlay(page, r.grid), shielded, md


# Image captions, shown as text above each image (show_label=False) so no label chip covers the page.
CAPTIONS = {
    "input": "**Screenshot** (any size; letterboxed to 1280×800)",
    "heat": "**Patch-logit heatmap** (red = high patch logit)",
    "shielded": "**Shielded view**: an illustration, not the sanitizer; it can also mask harmless text",
}


def build_ui(examples: list[tuple[str, str]]):
    import gradio as gr

    def run(img, cutoff):
        return analyze(img, cutoff)

    with gr.Blocks(title="PromptShield demo") as ui:
        gr.Markdown(BANNER)
        with gr.Row():
            with gr.Column():
                gr.Markdown(CAPTIONS["input"])
                inp = gr.Image(type="pil", label="Screenshot", show_label=False)
                cutoff = gr.Slider(-5.0, 5.0, value=DEFAULT_CUTOFF, step=0.5,
                                   label="Shield cutoff (patch logit; cells above it are grayed out)")
                btn = gr.Button("Score", variant="primary")
            result = gr.Markdown()
        with gr.Row():
            with gr.Column():
                gr.Markdown(CAPTIONS["heat"])
                heat = gr.Image(type="pil", format="png", label="Patch-logit heatmap", show_label=False)
            with gr.Column():
                gr.Markdown(CAPTIONS["shielded"])
                shielded = gr.Image(type="pil", format="png", label="Shielded view", show_label=False)
        outs = [heat, shielded, result]
        btn.click(run, [inp, cutoff], outs, api_name="score")
        inp.upload(run, [inp, cutoff], outs)
        cutoff.release(run, [inp, cutoff], outs)
        if examples:
            gr.Examples([[p, DEFAULT_CUTOFF] for p, _ in examples], [inp, cutoff], outs, fn=run,
                        run_on_click=True, cache_examples=False, example_labels=[lab for _, lab in examples],
                        label="Examples from the v1 test splits (the paper's heatmap figure pages)")
    return ui


def main() -> None:
    load()
    build_ui(committed_examples()).launch()


if __name__ == "__main__":
    main()
