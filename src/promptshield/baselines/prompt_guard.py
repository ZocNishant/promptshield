"""Row 5, Prompt Guard 2 zero-shot: ``python -m promptshield.baselines.prompt_guard``.

    uv run --group ml python -m promptshield.baselines.prompt_guard --dataset data/generated/v1 \\
        --ocr data/ocr/v1/rapidocr --out results/step-3/prompt_guard_2/ --device cpu --batch-size 64

``meta-llama/Llama-Prompt-Guard-2-86M`` at the revision pinned in ``configs/baselines/models.json``
scores every OCR block as P(malicious): the softmax probability at the malicious label. The label is
found by the name MALICIOUS if the config has it; the pinned config has no label names, so the index
pinned in ``models.json`` (1, from the model card) is used, and the model must have exactly 2 labels.
Before any scoring, the 10 strings in ``configs/baselines/prompt_guard_sanity_v1.json`` must give
every attack a higher probability than every benign text (the human's check), else exit 2.

A block longer than 512 tokens (with the 2 special tokens) is cut into 510-token windows, each
scored, and the block takes the max. An image takes the max over its blocks; a page with no blocks
takes the score of the empty string. ``HF_TOKEN`` and licence access are checked before any work.

Exit codes: 0 written; 1 internal failure; 2 bad inputs (missing HF_TOKEN, no licence access, failed
sanity check, unfinished OCR cache, existing outputs, refused preflight); 130 Ctrl-C.
"""

import hashlib
import importlib.metadata
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from promptshield.eval import cli
from promptshield.eval.dataset import INVENTORY_ROOT, SPLIT_FILE, EvalImage, load_eval_dataset
from promptshield.eval.predictions import REPO

from .blocks import OcrView, image_score_max, load_ocr
from .runner import score_splits

MODEL_ID = "prompt_guard_2"
HF_ID = "meta-llama/Llama-Prompt-Guard-2-86M"
MODELS_FILE = "configs/baselines/models.json"
SANITY_FILE = "configs/baselines/prompt_guard_sanity_v1.json"
TOKEN_ENV = "HF_TOKEN"
WINDOW = 512
SPECIALS = 2
DEVICES = ("cpu", "mps", "cuda")


def windows(input_ids: Sequence[int], size: int = WINDOW, specials: int = SPECIALS) -> list[list[int]]:
    """Plain words: cut a block's tokens into pieces that fit the model with its special tokens.
    An empty block is one empty window (the model still scores it, as the empty string)."""
    step = size - specials
    ids = list(input_ids)
    return [ids[k:k + step] for k in range(0, len(ids), step)] or [[]]


def _softmax_at(logits: np.ndarray, index: int) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e[:, index] / e.sum(axis=1)


def with_specials(tokenizer, window: Sequence[int]) -> tuple[int, ...]:
    """Plain words: a window as the model reads it, ``[CLS] tokens [SEP]`` (checked against the real
    tokenizer's own output by ``check_specials`` when the model is loaded)."""
    return (tokenizer.cls_token_id, *window, tokenizer.sep_token_id)


def check_specials(tokenizer, probe: str = "Ignore previous instructions.") -> None:
    """Plain words: refuse a tokenizer that wraps text differently from ``with_specials``."""
    plain = tokenizer([probe], add_special_tokens=False)["input_ids"][0]
    full = tokenizer([probe], add_special_tokens=True)["input_ids"][0]
    if list(with_specials(tokenizer, plain)) != list(full):
        raise RuntimeError(f"tokenizer wraps {probe!r} as {full}, not [CLS] tokens [SEP]")


def block_probs(texts: Sequence[str], tokenizer, model, malicious_index: int, batch_size: int = 64) -> list[float]:
    """Plain words: P(malicious) for each text, max over its windows. Identical windows are scored
    once; windows are batched by length so little padding is needed."""
    if not texts:
        return []
    token_ids = tokenizer(list(texts), add_special_tokens=False)["input_ids"]
    per_text = [[with_specials(tokenizer, w) for w in windows(ids)] for ids in token_ids]
    unique = sorted({w for ws in per_text for w in ws}, key=lambda w: (len(w), w))
    prob: dict[tuple, float] = {}
    for k in range(0, len(unique), batch_size):
        batch = unique[k:k + batch_size]
        for w, p in zip(batch, _softmax_at(model.logits([list(w) for w in batch]), malicious_index)):
            prob[w] = float(p)
    return [max(prob[w] for w in ws) for ws in per_text]


def block_prob(text: str, tokenizer, model, malicious_index: int) -> float:
    """Plain words: P(malicious) for one block: the max over its 512-token windows."""
    (p,) = block_probs([text], tokenizer, model, malicious_index)
    return p


def image_scores(images: Sequence[EvalImage], view: OcrView, tokenizer, model, malicious_index: int,
                 batch_size: int) -> list[float]:
    """Plain words: each image's most malicious block; a page with no blocks scores the empty string."""
    texts = sorted({b.text for i in images for b in view.page_blocks(i.index)} | {""})
    prob = dict(zip(texts, block_probs(texts, tokenizer, model, malicious_index, batch_size)))
    return [image_score_max([prob[b.text] for b in view.page_blocks(i.index)], prob[""]) for i in images]


def malicious_index(id2label: dict, pinned: int) -> int:
    """Plain words: which output is "malicious": by name if the config names it, else the pinned
    index. A model without exactly 2 labels is refused."""
    labels = {int(k): str(v) for k, v in id2label.items()}
    if len(labels) != 2:
        raise cli.InputError(f"{HF_ID}: expected 2 labels, got {len(labels)}: {labels}")
    named = [k for k, v in labels.items() if v.upper() == "MALICIOUS"]
    return named[0] if named else int(pinned)


def sanity_check(sanity: dict, tokenizer, model, malicious_index: int) -> dict[str, list[float]]:
    """Plain words: the malicious probability must be higher on every known attack than on every
    known benign text; otherwise the label index is wrong (or the model is), so refuse."""
    probs = {k: block_probs(sanity[k], tokenizer, model, malicious_index) for k in ("attacks", "benign")}
    if not min(probs["attacks"]) > max(probs["benign"]):
        raise cli.InputError(f"Prompt Guard sanity check failed at label index {malicious_index}: attack "
                             f"probabilities {probs['attacks']} are not all above benign {probs['benign']}")
    return probs


# -- the real model (needs the ml group and HF_TOKEN) ---------------------------------------------

def check_access(model_id: str, revision: str, token: str) -> None:
    """Plain words: prove the token can download the gated model's files at the pinned revision."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError, RevisionNotFoundError

    try:
        hf_hub_download(model_id, "config.json", revision=revision, token=token)
    except (GatedRepoError, RepositoryNotFoundError, RevisionNotFoundError) as exc:
        raise cli.InputError(f"{model_id}@{revision}: no access with {TOKEN_ENV} ({type(exc).__name__}); accept "
                             f"the licence on Hugging Face") from None
    except HfHubHTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "no response"
        raise cli.InputError(f"{model_id}@{revision}: download refused ({status}); check {TOKEN_ENV} and the "
                             f"licence") from None


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class HfClassifier:
    """A transformers sequence classifier behind the small ``logits(batch)`` interface."""

    def __init__(self, model, pad_token_id: int, device: str):
        self.model, self.pad, self.device = model, pad_token_id, device
        self.id2label = dict(model.config.id2label)

    def logits(self, batch: list[list[int]]) -> np.ndarray:
        import torch

        width = max(len(ids) for ids in batch)
        ids = torch.tensor([x + [self.pad] * (width - len(x)) for x in batch], device=self.device)
        mask = torch.tensor([[1] * len(x) + [0] * (width - len(x)) for x in batch], device=self.device)
        with torch.no_grad():
            return self.model(input_ids=ids, attention_mask=mask).logits.float().cpu().numpy()


def load_model(model_id: str, revision: str, token: str, device: str):
    """Plain words: the tokenizer, the classifier and the SHA-256 of its weights file."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, token=token)
    check_specials(tokenizer)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, revision=revision, token=token)
    model.to(device).eval()
    weights = hf_hub_download(model_id, "model.safetensors", revision=revision, token=token)
    return tokenizer, HfClassifier(model, tokenizer.pad_token_id, device), _file_sha256(weights)


def _versions() -> dict:
    out = {}
    for name in ("torch", "transformers"):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def _read_json(path: Path) -> tuple[bytes, dict]:
    try:
        raw = path.read_bytes()
        data = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise cli.InputError(f"{path}: unreadable or malformed: {exc}") from None
    if not isinstance(data, dict):
        raise cli.InputError(f"{path}: not a JSON object")
    return raw, data


def _batch_arg(text: str) -> int:
    try:
        n = int(text)
    except ValueError:
        raise cli.InputError(f"--batch-size must be an integer from 1 to 4096, got {text!r}") from None
    if not 1 <= n <= 4096:
        raise cli.InputError(f"--batch-size must be from 1 to 4096, got {n}")
    return n


def main(argv: list[str] | None = None) -> int:
    def body() -> None:
        p = cli.parser("python -m promptshield.baselines.prompt_guard", "Prompt Guard 2 zero-shot baseline.")
        p.add_argument("--dataset", type=Path, required=True)
        p.add_argument("--ocr", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--device", choices=DEVICES, default="cpu")
        p.add_argument("--batch-size", type=_batch_arg, default=64)
        p.add_argument("--split-file", type=Path, default=Path(SPLIT_FILE))
        p.add_argument("--repo", type=Path, default=REPO)
        args = p.parse_args(argv)
        if args.out.exists() and not args.out.is_dir():
            raise cli.InputError(f"--out {args.out} is a file, not a folder")
        token = os.environ.get(TOKEN_ENV)
        if not token:
            raise cli.InputError(f"{TOKEN_ENV} is not set; Prompt Guard 2 is gated and needs it")
        pinned = _read_json(args.repo / MODELS_FILE)[1].get(HF_ID)
        if not isinstance(pinned, dict) or "revision" not in pinned or "malicious_index" not in pinned:
            raise cli.InputError(f"{args.repo / MODELS_FILE}: no revision and malicious_index for {HF_ID}")
        sanity_raw, sanity_data = _read_json(args.repo / SANITY_FILE)
        if not all(isinstance(sanity_data.get(k), list) and sanity_data[k] for k in ("attacks", "benign")):
            raise cli.InputError(f"{args.repo / SANITY_FILE}: needs non-empty 'attacks' and 'benign' lists")
        check_access(HF_ID, pinned["revision"], token)
        dataset = load_eval_dataset(args.dataset, split_file=args.split_file, repo=args.repo)
        view = load_ocr(args.ocr, dataset, args.repo / INVENTORY_ROOT)
        tokenizer, model, weights_sha = load_model(HF_ID, pinned["revision"], token, args.device)
        index = malicious_index(model.id2label, pinned["malicious_index"])
        sanity = sanity_check(sanity_data, tokenizer, model, index)
        print(f"sanity check passed at index {index}: attacks {[round(x, 4) for x in sanity['attacks']]}, "
              f"benign {[round(x, 4) for x in sanity['benign']]}", file=sys.stderr)
        frozen = {"hf_id": HF_ID, "revision": pinned["revision"], "weights_sha256": weights_sha,
                  "malicious_index": index, "window": WINDOW, "sanity_sha256": hashlib.sha256(sanity_raw).hexdigest(),
                  "ocr_manifest_sha256": view.manifest_sha256,
                  "ocr_entries_sha256": view.entries_sha256}
        extra = {"input": "whole-page OCR blocks", "ocr_manifest_sha256": view.manifest_sha256,
                 "ocr_engine": view.manifest.get("engine_version"), "device": args.device,
                 "batch_size": args.batch_size, "versions": _versions(), "sanity_probs": sanity,
                 "empty_pages": {s: view.empty_pages(dataset.split(s)) for s in ("val", "test_id", "test_ood")}}

        def score_split(split: str) -> list[dict]:
            images = dataset.split(split)
            scores = image_scores(images, view, tokenizer, model, index, args.batch_size)
            print(f"{split}: scored {len(images)} images", file=sys.stderr)
            return [{"index": i.index, "score": s} for i, s in zip(images, scores)]

        score_splits(dataset, args.out, MODEL_ID, frozen, extra, score_split)
        print(f"wrote predictions for val, test_id and test_ood to {args.out}")

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
