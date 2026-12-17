"""PromptShield local demo (research prototype): score one screenshot with the lean ResNet-50 checkpoint.

    uv sync --group ml --group demo
    PROMPTSHIELD_CKPT=~/promptshield-runs/step-4-lean/<resnet50 run>/checkpoints uv run python app/demo.py

or pass ``--checkpoint``. The checkpoint is never committed. See docs/GUIDE.md "Try the demo".
"""

import argparse
import json
import os
import sys
from pathlib import Path

from PIL import Image

from promptshield.demo.core import (
    CKPT_ENV,
    PREDICTIONS_DIR,
    THRESHOLD_FILE,
    H,
    W,
    check_sha,
    example_picks,
    fit_page,
    load_model,
    load_threshold,
    overlay,
    pick_device,
    resolve_checkpoint,
    score_page,
)

INTRO = f"""
# PromptShield demo

**Research prototype; weak on unseen attack types.** Trained only on synthetic pages from the v1 generator.
Test AUROC of this checkpoint: 0.61 on attack families it saw (test_id), 0.47 on held-out families
(test_ood, chance level). Expect many misses and false alarms; do not rely on it to protect a real agent.

**Input:** any screenshot. The v1 dataset is Chromium viewport captures at exactly {W}×{H}, so an image of
another size is scaled (aspect ratio kept) to fit inside {W}×{H} and padded with white on the right and
bottom. A {W}×{H} screenshot goes in unchanged. Text that ends up much smaller or larger than in the
training renders is outside what the model saw.

**Verdict:** score = sigmoid(image logit); "injection" when score ≥ the frozen validation threshold
(chosen on val so that at most 5% of clean val pages are flagged; never refit here).
**Heatmap:** the model's 25×40 patch logits (one cell = 32×32 px), red on a greyed page; logit ≤ −5 is
transparent, ≥ +5 is full red.
"""


def build_ui(model, threshold: float, device: str, examples: list[tuple[str, str]]):
    import gradio as gr

    def run(img):
        if img is None:
            return None, None, "Upload a screenshot."
        page = fit_page(img)
        r = score_page(model, page, threshold, device)
        verdict = "⚠️ **Injection flagged**" if r.flagged else "✅ **No injection flagged**"
        md = (f"{verdict}\n\nScore **{r.score:.4f}** {'≥' if r.flagged else '<'} threshold **{threshold:.4f}** "
              f"(image logit {r.logit:+.2f}; max patch logit {r.grid.max():+.2f}).\n\n"
              f"Input {img.width}×{img.height} → {W}×{H}"
              f"{'' if img.size == (W, H) else ' (scaled to fit, white padding right/bottom)'}.")
        return page, overlay(page, r.grid), md

    with gr.Blocks(title="PromptShield demo") as ui:
        gr.Markdown(INTRO)
        with gr.Row():
            inp = gr.Image(type="pil", label="Screenshot (any size)")
            verdict = gr.Markdown()
        with gr.Row():
            fitted = gr.Image(type="pil", label=f"Model input ({W}×{H})")
            heat = gr.Image(type="pil", label="Patch-logit heatmap")
        btn = gr.Button("Score", variant="primary")
        btn.click(run, inp, [fitted, heat, verdict])
        inp.upload(run, inp, [fitted, heat, verdict])
        if examples:
            gr.Examples([[p] for p, _ in examples], inp, [fitted, heat, verdict], fn=run, run_on_click=True,
                        example_labels=[lab for _, lab in examples],
                        label="Examples from the v1 test splits (label = selection rule; scores from the "
                              "committed test predictions, compared with the frozen threshold)")
    return ui


EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"


def committed_examples(folder: Path = EXAMPLES_DIR) -> list[tuple[str, str]]:
    """The four screenshots committed under app/examples/ (the paper's heatmap figure images, fixed median
    rule), each labelled with its selection rule and committed score."""
    meta = folder / "examples.json"
    if not meta.is_file():
        return []
    record = json.loads(meta.read_text())
    t = record["threshold"]
    return [(str(folder / e["file"]),
             f"{e['panel']} · #{e['index']} · score {e['score']:.3f} {'≥' if e['score'] >= t else '<'} thr")
            for e in record["examples"]]


def find_examples(dataset: Path, threshold: float, preds_dir: Path = PREDICTIONS_DIR) -> list[tuple[str, str]]:
    manifest = dataset / "manifest.jsonl"
    if not manifest.is_file():
        print(f"no examples: {manifest} not found", file=sys.stderr)
        return []
    out = []
    for index, label in example_picks(manifest, preds_dir, threshold):
        p = dataset / "images" / f"{index:05d}.png"
        with Image.open(p) as im:
            if im.size != (W, H):
                raise ValueError(f"{p}: {im.size}, expected {W}x{H}")
        out.append((str(p), label))
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--checkpoint", help=f"model.pt or its checkpoints/ folder (default: ${CKPT_ENV})")
    p.add_argument("--device", default="auto", help="auto (mps if available, else cpu), cpu or mps")
    p.add_argument("--dataset", type=Path, default=None,
                   help="pick the examples from a v1 dataset instead of the committed app/examples/")
    p.add_argument("--threshold-file", type=Path, default=THRESHOLD_FILE)
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="public Gradio link (Colab)")
    a = p.parse_args(argv)
    ckpt = resolve_checkpoint(a.checkpoint, os.environ)
    sha = check_sha(ckpt)
    print(f"checkpoint {ckpt}" + (f" (sha256 matches run.json: {sha[:12]}…)" if sha else " (no run.json to check)"))
    device = pick_device(a.device)
    model = load_model(ckpt, device)
    threshold = load_threshold(a.threshold_file)
    print(f"device {device}; threshold {threshold:.6f} from {a.threshold_file}")
    examples = find_examples(a.dataset, threshold) if a.dataset else committed_examples()
    build_ui(model, threshold, device, examples).launch(server_name="127.0.0.1", server_port=a.port, share=a.share)
    return 0


if __name__ == "__main__":
    sys.exit(main())
