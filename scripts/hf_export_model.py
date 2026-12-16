"""Convert the v1.0 release checkpoint to a Hugging Face model folder and check the conversion.

Plain words:
1. The checkpoint must have the release SHA-256 (``f2717805…70ab6``); it is read with
   ``torch.load(weights_only=True)`` and must fill the ResNet-50 network exactly (strict load).
2. ``--out`` gets three files: ``model.safetensors`` (the same 269 float32 tensors), ``config.json``
   (backbone, heads, input size, normalization, 25x40 patch grid, and the frozen val threshold read
   from ``results/step-4/lean/resnet50/val_threshold.json``) and ``README.md`` (the model card, copied
   from ``docs/hf/promptshield-resnet50-card.md``). Nothing else, so the folder can be uploaded as is.
3. Check: the folder is loaded back with ``promptshield.hub.load_local`` (no pickle) and run beside
   the SHA-verified ``.pt`` loaded by the demo's own loader (``promptshield.demo.core.load_model``,
   training model defaults, independent of config.json) on the four ``app/examples`` pages on CPU.
   Both models' logits and grids must be finite, and image logits, scores and 25x40 patch logits must
   agree within 1e-5.

``--out`` must not exist, or with ``--replace`` must hold only those three files (then it is rebuilt).

Usage: uv run python scripts/hf_export_model.py [--checkpoint checkpoints/promptshield-resnet50-v1.pt]
       [--out data/hf/promptshield-resnet50] [--replace]
"""

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from promptshield import hub
from promptshield.demo.core import GRID, H, W, sha256_file, to_array

# torch-free on purpose, so the fast (no ml group) tests can import this script. They must equal
# promptshield.train.model's constants (an ml test checks), and the release check below would catch a
# wrong value anyway: its reference model is built by the demo loader from the training defaults.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

RELEASE_SHA256 = "f2717805b6f9b4629e5fc935aeb795126bd0d82927d7b8d9787188d3b5370ab6"
RELEASE_URL = "https://github.com/ZocNishant/promptshield/releases/download/v1.0/promptshield-resnet50-v1.pt"
CHECKPOINT = REPO / "checkpoints" / "promptshield-resnet50-v1.pt"
OUT = REPO / "data" / "hf" / "promptshield-resnet50"
CARD = REPO / "docs" / "hf" / "promptshield-resnet50-card.md"
THRESHOLD_FILE = REPO / "results" / "step-4" / "lean" / "resnet50" / "val_threshold.json"
EXAMPLES = REPO / "app" / "examples"
EXPORT_FILES = ("README.md", hub.CONFIG_NAME, hub.WEIGHTS_NAME)
TOLERANCE = 1e-5


def make_config(threshold: dict) -> dict:
    """config.json for the lean ResNet-50; ``threshold`` is the parsed val_threshold.json."""
    head = threshold["headline"]
    if threshold.get("model_id") != "lean_resnet50" or head.get("mode") != "value":
        raise ValueError(f"expected a lean_resnet50 threshold with mode 'value', got {threshold.get('model_id')!r} "
                         f"mode {head.get('mode')!r}")
    return {
        "format": hub.FORMAT,
        "format_version": hub.FORMAT_VERSION,
        "model_id": "lean_resnet50",
        "outputs": {"image_logit": "shape (B,); score = sigmoid(image_logit)",
                    "patch_logits": "shape (B, 25, 40); one logit per 32x32 px cell, row-major from the top-left"},
        "backbone": {"name": "resnet50", "source": "torchvision resnet50, conv1 through layer4 (no avgpool or fc)",
                     "init": "torchvision ResNet50_Weights.IMAGENET1K_V2, then fine-tuned end to end",
                     "channels": 2048, "stride": 32, "batchnorm": "frozen_statistics"},
        "image_head": {"type": "linear", "pooling": ["global_average", "global_max"], "in_features": 4096,
                       "out_features": 1},
        "patch_head": {"type": "conv1x1", "in_channels": 2048, "out_channels": 1},
        "input": {"width": W, "height": H, "channels": "RGB", "layout": "NCHW", "range": [0.0, 1.0],
                  "dtype": "float32",
                  "fit": "other sizes: scale to fit 1280x800 (bicubic, aspect kept), pad white right/bottom "
                         "(promptshield.demo.core.fit_page)"},
        "normalization": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD), "applied_inside_model": True},
        "patch_grid": list(GRID),
        "patch_size_px": 32,
        "threshold": {"value": head["threshold"], "applies_to": "sigmoid(image_logit)", "rule": threshold["rule"],
                      "achieved_val_clean_fpr": head["achieved_val_clean_fpr"],
                      "source": "results/step-4/lean/resnet50/val_threshold.json"},
        "source_checkpoint": {"file": "promptshield-resnet50-v1.pt", "sha256": RELEASE_SHA256, "url": RELEASE_URL},
        "training": {"seed": 0, "updates": 6750, "dataset": "zocnishant/promptshield-v1"},
    }


def prepare_out(out: Path, replace: bool) -> None:
    """Refuse an existing ``out`` unless ``replace`` and it holds only the export's own files."""
    out = out.resolve()
    if out.is_symlink() or out.exists():
        if not replace:
            raise SystemExit(f"{out} exists; pass --replace to rebuild it")
        if not out.is_dir():
            raise SystemExit(f"{out} is not a folder; refusing to replace it")
        extra = sorted(p.name for p in out.iterdir() if p.name not in EXPORT_FILES)
        if extra:
            raise SystemExit(f"{out} holds files this script did not write ({extra}); refusing to delete it")
        shutil.rmtree(out)
    out.mkdir(parents=True)


def write_export(state_dict: dict, config: dict, card: Path, out: Path) -> None:
    from safetensors.torch import save_file

    hub.check_config(config)
    tensors = {k: v.detach().cpu().contiguous() for k, v in state_dict.items()}
    save_file(tensors, out / hub.WEIGHTS_NAME,
              metadata={"format": "pt", "source_sha256": config["source_checkpoint"]["sha256"]})
    (out / hub.CONFIG_NAME).write_text(json.dumps(config, indent=1) + "\n", encoding="utf-8")
    shutil.copyfile(card, out / "README.md")


def load_reference(checkpoint: Path):
    """The SHA-verified release .pt through the demo's loader (training defaults, strict load,
    weights_only=True), as the reference that does not depend on config.json or promptshield.hub."""
    from promptshield.demo.core import load_model

    got = sha256_file(checkpoint)
    if got != RELEASE_SHA256:
        raise SystemExit(f"{checkpoint}: sha256 {got} != release {RELEASE_SHA256}")
    return load_model(checkpoint.resolve(), "cpu").eval()  # reads configs/step4/spike.json from the repo root


def example_pages() -> list[Path]:
    files = [EXAMPLES / e["file"] for e in json.loads((EXAMPLES / "examples.json").read_text())["examples"]]
    if len(files) != 4:
        raise SystemExit(f"expected 4 example pages in {EXAMPLES}, found {len(files)}")
    return files


def compare(model_a, model_b, pages: list[Path]) -> list[dict]:
    """Per page: max |difference| of image logit, score and patch logits between two models (CPU, fp32)."""
    import numpy as np
    import torch
    from PIL import Image

    rows = []
    with torch.no_grad():
        for page in pages:
            x = torch.from_numpy(to_array(Image.open(page)))[None]
            (za, pa), (zb, pb) = model_a(x), model_b(x)
            if tuple(pa.shape) != (1, *GRID) or tuple(pb.shape) != (1, *GRID):
                raise AssertionError(f"{page.name}: patch grids {tuple(pa.shape)} / {tuple(pb.shape)}")
            for name, t in (("image logit A", za), ("patch logits A", pa), ("image logit B", zb),
                            ("patch logits B", pb)):
                if not bool(torch.isfinite(t).all()):
                    raise AssertionError(f"{page.name}: non-finite {name}")
            za, zb = float(za[0]), float(zb[0])
            rows.append({"page": page.name, "logit": za, "score": 1 / (1 + math.exp(-za)),
                         "logit_diff": abs(za - zb),
                         "score_diff": abs(1 / (1 + math.exp(-za)) - 1 / (1 + math.exp(-zb))),
                         "patch_diff": float(np.abs(pa.numpy() - pb.numpy()).max())})
    return rows


def within_tolerance(rows: list[dict]) -> bool:
    """True when every difference is <= TOLERANCE (a NaN difference counts as a failure)."""
    return all(r[k] <= TOLERANCE for r in rows for k in ("logit_diff", "score_diff", "patch_diff"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--replace", action="store_true", help="rebuild --out if it holds only this export's files")
    args = ap.parse_args(argv)

    import os

    args.checkpoint, args.out = args.checkpoint.resolve(), args.out.resolve()  # before the chdir
    os.chdir(REPO)  # the demo loader reads configs/step4/spike.json relative to the repo root
    pt_model = load_reference(args.checkpoint)
    print(f"checkpoint sha256 OK: {RELEASE_SHA256}")
    config = make_config(json.loads(THRESHOLD_FILE.read_text()))

    prepare_out(args.out, args.replace)
    write_export(pt_model.state_dict(), config, CARD, args.out)
    print(f"wrote {', '.join(EXPORT_FILES)} to {args.out}")

    st_model, _ = hub.load_local(args.out)
    rows = compare(st_model, pt_model, example_pages())
    for r in rows:
        print(f"  {r['page']}: score {r['score']:.6f}  |dlogit| {r['logit_diff']:.2e}  "
              f"|dscore| {r['score_diff']:.2e}  max|dpatch| {r['patch_diff']:.2e}")
    if not within_tolerance(rows):
        raise SystemExit(f"safetensors and .pt outputs differ by more than {TOLERANCE} (see above)")
    worst = max(max(r["logit_diff"], r["score_diff"], r["patch_diff"]) for r in rows)
    print(f"safetensors matches .pt on {len(rows)} example pages (max diff {worst:.2e} <= {TOLERANCE})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
