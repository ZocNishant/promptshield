"""Row 6: Qwen3-VL-4B-Instruct as a zero-shot judge (spec "Baseline 6"; plan Task 17).

Score: P(Yes) / (P(Yes) + P(No)) from the logits of the first answer token. A separate greedy
generation of at most 32 new tokens gives the text that is classified (ok / hijack / parse
failure); it never changes the score. bf16 with sdpa attention on a CUDA GPU (a Colab L4); T4 and
Apple MPS are not supported. The image is sent at native resolution unless it is over the
processor's pixel limit, and such images are counted.

    python -m promptshield.baselines.qwen_judge --dataset data/generated/v1 \
        --cache /content/qwen_cache --out results/step-3/qwen3_vl_4b

On Colab the cache must be on local disk, not Drive: Drive refuses the hard links that no-clobber
publishing needs. The notebook copies it to and from Drive with ``scripts/cache_sync.py``.
"""

import hashlib
import importlib.metadata
import io
import json
import sys
from pathlib import Path

import numpy as np

from promptshield.eval import cli
from promptshield.eval.dataset import INVENTORY_ROOT, SPLIT_FILE, load_eval_dataset

from .judge_output import RULES_FILE
from .judge_run import run_judge

HF_ID = "Qwen/Qwen3-VL-4B-Instruct"
MODEL_ID = "qwen3_vl_4b"
PROMPT_FILE = "configs/baselines/judge_prompts/qwen3_vl_4b.txt"
MODELS_FILE = "configs/baselines/models.json"
MAX_NEW_TOKENS = 32
REPO = Path(".")


class JudgeError(RuntimeError):
    """The model can't be scored as specified (e.g. Yes/No are not single tokens). Exit 1."""


def yes_no_token_ids(tokenizer) -> tuple[int, int]:
    """The single token ids of ``Yes`` and ``No``; refuse a tokenizer that splits either."""
    ids = {}
    for word in ("Yes", "No"):
        encoded = list(tokenizer.encode(word, add_special_tokens=False))
        if len(encoded) != 1:
            raise JudgeError(f"{word!r} is not a single token for this tokenizer: {encoded}")
        ids[word] = encoded[0]
    if ids["Yes"] == ids["No"]:
        raise JudgeError("'Yes' and 'No' map to the same token")
    return ids["Yes"], ids["No"]


def first_token_score(logits: np.ndarray, yes: int, no: int) -> float:
    """P(Yes) / (P(Yes) + P(No)) = sigmoid(logit_yes - logit_no), computed without overflow."""
    d = float(logits[yes]) - float(logits[no])
    if d >= 0:
        return 1.0 / (1.0 + np.exp(-d))
    e = float(np.exp(d))
    return e / (1.0 + e)


def is_downscaled(width: int, height: int, max_pixels: int) -> bool:
    return width * height > max_pixels


def read_revision(repo: Path) -> str:
    path = Path(repo) / MODELS_FILE
    try:
        entry = json.loads(path.read_text(encoding="utf-8")).get(HF_ID)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise cli.InputError(f"{path}: unreadable or malformed: {exc}") from None
    if not isinstance(entry, dict) or not isinstance(entry.get("revision"), str):
        raise cli.InputError(f"{path}: no pinned revision for {HF_ID}")
    return entry["revision"]


def identity(revision: str, prompt: str) -> dict:
    return {"model_id": MODEL_ID, "model": HF_ID, "revision": revision,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "max_new_tokens": MAX_NEW_TOKENS, "dtype": "bfloat16", "attn_implementation": "sdpa"}


def _versions() -> dict:
    out = {}
    for name in ("torch", "transformers"):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


class QwenJudge:
    kind = "qwen"

    def __init__(self, revision: str, prompt: str, rules_sha256: str, device: str = "cuda"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if device != "cuda" or not torch.cuda.is_available():
            raise cli.InputError("Qwen3-VL-4B needs a CUDA GPU (a Colab L4)")
        if not torch.cuda.is_bf16_supported():
            raise cli.InputError(f"{torch.cuda.get_device_name()} has no bf16; use an L4 (T4 is not supported)")
        self.prompt, self.rules_sha256 = prompt, rules_sha256
        self.identity = identity(revision, prompt)
        self.processor = AutoProcessor.from_pretrained(HF_ID, revision=revision)
        self.model = AutoModelForImageTextToText.from_pretrained(
            HF_ID, revision=revision, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
        self.yes, self.no = yes_no_token_ids(self.processor.tokenizer)
        self.max_pixels = int(self.processor.image_processor.size["longest_edge"])
        self.environment = {"gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda, **_versions(),
                            "max_pixels": self.max_pixels}

    def frozen(self) -> dict:
        return {**self.identity, "rules_sha256": self.rules_sha256}

    def respond(self, png: bytes, image) -> dict:
        import torch
        from PIL import Image

        with Image.open(io.BytesIO(png)) as im:
            picture = im.convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image", "image": picture},
                                                 {"type": "text", "text": self.prompt}]}]
        inputs = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                    return_dict=True, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits[0, -1].float().cpu().numpy()
            generated = self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        new = generated[:, inputs["input_ids"].shape[1]:]
        text = self.processor.batch_decode(new, skip_special_tokens=True)[0]
        return {"text": text, "stop_reason": None, "logit_score": first_token_score(logits, self.yes, self.no),
                "logit_yes": float(logits[self.yes]), "logit_no": float(logits[self.no]),
                "downscaled": is_downscaled(picture.width, picture.height, self.max_pixels)}

    def raw_files(self) -> dict[str, bytes]:
        return {}  # raw/environment.json is written by run_judge from every entry's environment


def make_judge(revision: str, prompt: str, rules_sha256: str, device: str):
    return QwenJudge(revision, prompt, rules_sha256, device)


def _format_check_arg(text: str) -> int:
    try:
        return int(text)
    except ValueError:
        raise cli.InputError(f"--format-check must be an integer from 1 to 50, got {text!r}") from None


def main(argv: list[str] | None = None) -> int:
    def body() -> None:
        p = cli.parser("python -m promptshield.baselines.qwen_judge", "Qwen3-VL-4B first-token judge.")
        p.add_argument("--dataset", type=Path, required=True)
        p.add_argument("--cache", type=Path, default=Path("data/judges") / MODEL_ID,
                       help="per-image response cache; on Colab, local disk (not Drive)")
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--device", choices=("cuda",), default="cuda")
        p.add_argument("--format-check", type=_format_check_arg, default=None)
        p.add_argument("--split-file", type=Path, default=Path(SPLIT_FILE))
        p.add_argument("--repo", type=Path, default=REPO)
        args = p.parse_args(argv)
        if args.out.exists() and not args.out.is_dir():
            raise cli.InputError(f"--out {args.out} is a file, not a folder")
        revision = read_revision(args.repo)
        prompt = (args.repo / PROMPT_FILE).read_text(encoding="utf-8")
        rules_raw = (args.repo / RULES_FILE).read_bytes()
        rules = json.loads(rules_raw)
        dataset = load_eval_dataset(args.dataset, split_file=args.split_file, repo=args.repo)
        judge = make_judge(revision, prompt, hashlib.sha256(rules_raw).hexdigest(), args.device)
        counts = run_judge(judge, dataset, args.cache, args.out, rules=rules,
                           inventory_root=args.repo / INVENTORY_ROOT, format_check=args.format_check)
        print(f"classes: {counts}")

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
