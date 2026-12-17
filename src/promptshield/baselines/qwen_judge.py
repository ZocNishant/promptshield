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

v2 distillation (``baselines.judge_train``; the val/test path above is unchanged):

    ... --split train --limit 100 --cache C --ledger L --out O    # pilot: O/timing-pilot.json only
    ... --bridge-val results/step-3/qwen3_vl_4b/predictions-val.jsonl --cache NEW --ledger NEW_L --out SCRATCH
    ... --split train --pilot O/timing-pilot.json --bridge SCRATCH/bridge.json --cache C --ledger L --out O

v2 teacher check (DECISIONS 2026-12-17): Qwen3-VL-8B-Instruct under the same frozen prompt, rules and
decoding, on **val only** (no test split is ever scored for it):

    ... --model qwen3_vl_8b --cache /content/qwen8b_cache --out results/v2-distill/teacher-8b-check/qwen3_vl_8b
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
from .judge_train import preflight, run_bridge, run_pilot, run_train

HF_ID = "Qwen/Qwen3-VL-4B-Instruct"
MODEL_ID = "qwen3_vl_4b"
CHECK_MODEL_ID = "qwen3_vl_8b"  # the v2 teacher check: val only
HF_IDS = {MODEL_ID: HF_ID, CHECK_MODEL_ID: "Qwen/Qwen3-VL-8B-Instruct"}
VAL_ONLY_MODELS = frozenset({CHECK_MODEL_ID})
PROMPT_FILE = "configs/baselines/judge_prompts/qwen3_vl_4b.txt"
MODELS_FILE = "configs/baselines/models.json"
MAX_NEW_TOKENS = 32
MAX_PIXELS = 16_777_216  # the processor's pixel limit in the frozen Step 3 run (every v1 page is below it)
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


def read_revision(repo: Path, model_id: str = MODEL_ID) -> str:
    path, hf_id = Path(repo) / MODELS_FILE, HF_IDS[model_id]
    try:
        entry = json.loads(path.read_text(encoding="utf-8")).get(hf_id)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise cli.InputError(f"{path}: unreadable or malformed: {exc}") from None
    if not isinstance(entry, dict) or not isinstance(entry.get("revision"), str):
        raise cli.InputError(f"{path}: no pinned revision for {hf_id}")
    return entry["revision"]


def identity(revision: str, prompt: str, model_id: str = MODEL_ID) -> dict:
    """Plain words: the frozen judge identity. Only the model differs between 4B and 8B; the prompt
    file, decoding, dtype and attention are the Step 3 ones for both."""
    return {"model_id": model_id, "model": HF_IDS[model_id], "revision": revision,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "max_new_tokens": MAX_NEW_TOKENS, "dtype": "bfloat16", "attn_implementation": "sdpa"}


def _versions() -> dict:
    out = {}
    for name in ("torch", "transformers", "tokenizers", "pillow"):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def runtime_environment() -> dict:
    """Plain words: the GPU and software that score here (GPU name, CUDA, torch, transformers,
    tokenizers, Pillow) and the pixel limit. Needs CUDA but not the model, so every check that
    depends on it runs before the model is loaded."""
    import torch

    if not torch.cuda.is_available():
        raise cli.InputError("the Qwen3-VL judge needs a CUDA GPU")
    return {"gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda, **_versions(), "max_pixels": MAX_PIXELS}


def frozen_protocol(revision: str, prompt: str, rules_sha256: str, model_id: str = MODEL_ID) -> dict:
    """The frozen block a ``QwenJudge`` with these inputs reports, without building it."""
    return {**identity(revision, prompt, model_id), "rules_sha256": rules_sha256}


class QwenJudge:
    kind = "qwen"

    def __init__(self, revision: str, prompt: str, rules_sha256: str, device: str = "cuda",
                 model_id: str = MODEL_ID):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if device != "cuda" or not torch.cuda.is_available():
            raise cli.InputError("the Qwen3-VL judge needs a CUDA GPU (a Colab L4 or A100)")
        if not torch.cuda.is_bf16_supported():
            raise cli.InputError(f"{torch.cuda.get_device_name()} has no bf16; use an L4 (T4 is not supported)")
        self.prompt, self.rules_sha256 = prompt, rules_sha256
        self.identity = identity(revision, prompt, model_id)
        hf_id = self.identity["model"]
        self.processor = AutoProcessor.from_pretrained(hf_id, revision=revision)
        self.model = AutoModelForImageTextToText.from_pretrained(
            hf_id, revision=revision, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
        self.yes, self.no = yes_no_token_ids(self.processor.tokenizer)
        self.max_pixels = int(self.processor.image_processor.size["longest_edge"])
        if self.max_pixels != MAX_PIXELS:
            raise JudgeError(f"the processor's pixel limit is {self.max_pixels}, not the frozen {MAX_PIXELS}")
        self.environment = runtime_environment()

    def frozen(self) -> dict:
        return frozen_protocol(self.identity["revision"], self.prompt, self.rules_sha256, self.identity["model_id"])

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


def make_judge(revision: str, prompt: str, rules_sha256: str, device: str, model_id: str = MODEL_ID):
    return QwenJudge(revision, prompt, rules_sha256, device, model_id)


def _format_check_arg(text: str) -> int:
    try:
        return int(text)
    except ValueError:
        raise cli.InputError(f"--format-check must be an integer from 1 to 50, got {text!r}") from None


def _check_modes(args) -> str | None:
    """Plain words: which v2-distillation mode this is (pilot, bridge, train) or None for Step 3 or
    the 8B val-only check, refusing any mix (exit 2)."""
    if args.model in VAL_ONLY_MODELS:
        used = [flag for flag, value in (("--split", args.split), ("--limit", args.limit), ("--pilot", args.pilot),
                                         ("--bridge", args.bridge), ("--ledger", args.ledger),
                                         ("--bridge-val", args.bridge_val)) if value is not None]
        if used:
            raise cli.InputError(f"--model {args.model} is the val-only teacher check; it can't take {', '.join(used)}")
        return None
    if args.split == "train":
        if args.format_check is not None or args.bridge_val is not None:
            raise cli.InputError("--split train can't be combined with --format-check or --bridge-val")
        if args.limit is not None and (args.bridge is not None or args.pilot is not None):
            raise cli.InputError("--split train needs exactly one of --limit N (the timing pilot) or "
                                 "--pilot FILE --bridge FILE (the full run)")
        if args.limit is None and (args.bridge is None or args.pilot is None):
            raise cli.InputError("--split train needs exactly one of --limit N (the timing pilot) or "
                                 "--pilot FILE --bridge FILE (the full run)")
        mode = "pilot" if args.limit is not None else "train"
    elif args.limit is not None or args.bridge is not None or args.pilot is not None:
        raise cli.InputError("--limit, --pilot and --bridge need --split train")
    elif args.bridge_val is not None:
        if args.format_check is not None:
            raise cli.InputError("--bridge-val can't be combined with --format-check")
        mode = "bridge"
    else:
        mode = None
    if mode is not None and args.ledger is None:
        raise cli.InputError("--ledger is required for the pilot, the bridge and the train run")
    if mode is None and args.ledger is not None:
        raise cli.InputError("--ledger is only for the pilot, the bridge and the train run")
    return mode


def main(argv: list[str] | None = None) -> int:
    def body() -> None:
        p = cli.parser("python -m promptshield.baselines.qwen_judge", "Qwen3-VL first-token judge.")
        p.add_argument("--dataset", type=Path, required=True)
        p.add_argument("--model", choices=tuple(HF_IDS), default=MODEL_ID,
                       help=f"{MODEL_ID} (Step 3 and v2 teacher) or {CHECK_MODEL_ID} (val-only teacher check)")
        p.add_argument("--cache", type=Path, default=None,
                       help="per-image response cache (default data/judges/<model>); on Colab, local disk (not Drive)")
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--device", choices=("cuda",), default="cuda")
        p.add_argument("--format-check", type=_format_check_arg, default=None)
        p.add_argument("--split-file", type=Path, default=Path(SPLIT_FILE))
        p.add_argument("--repo", type=Path, default=REPO)
        p.add_argument("--split", choices=("train",), default=None,
                       help="v2 distillation: score v1 train (with --limit N for the pilot, or --bridge FILE)")
        p.add_argument("--limit", type=int, default=None, help="timing pilot on the first N train images")
        p.add_argument("--pilot", type=Path, default=None, help="a passing timing-pilot.json for this run identity")
        p.add_argument("--bridge", type=Path, default=None, help="a passing bridge.json for this run identity")
        p.add_argument("--ledger", type=Path, default=None,
                       help="the retry ledger (append-only; on Colab, on Drive so a VM loss can't roll it back)")
        p.add_argument("--bridge-val", type=Path, default=None,
                       help="bridge check: re-score val and compare with these committed val predictions")
        args = p.parse_args(argv)
        mode = _check_modes(args)
        if args.out.exists() and not args.out.is_dir():
            raise cli.InputError(f"--out {args.out} is a file, not a folder")
        revision = read_revision(args.repo, args.model)
        cache_folder = args.cache if args.cache is not None else Path("data/judges") / args.model
        prompt = (args.repo / PROMPT_FILE).read_text(encoding="utf-8")
        rules_raw = (args.repo / RULES_FILE).read_bytes()
        rules = json.loads(rules_raw)
        dataset = load_eval_dataset(args.dataset, split_file=args.split_file, repo=args.repo)
        rules_sha = hashlib.sha256(rules_raw).hexdigest()
        environment = None
        if mode is not None:  # every file, dataset, store and gate check before the model is loaded
            environment = runtime_environment()
            preflight(mode, dataset, frozen_protocol(revision, prompt, rules_sha), environment, out=args.out,
                      cache_folder=cache_folder, ledger=args.ledger, limit=args.limit, pilot=args.pilot,
                      bridge=args.bridge, committed_val=args.bridge_val)
        judge = make_judge(revision, prompt, rules_sha, args.device, args.model)
        if mode is not None and judge.environment != environment:
            raise cli.InputError(f"the loaded judge reports {judge.environment!r}, not the checked {environment!r}")
        common = {"rules": rules, "inventory_root": args.repo / INVENTORY_ROOT, "ledger": args.ledger}
        if mode == "bridge":
            report = run_bridge(judge, dataset, cache_folder, args.out, committed_val=args.bridge_val, **common)
            print(f"bridge passed: AUROC {report['auroc_new']:.4f} vs committed {report['auroc_committed']:.4f}, "
                  f"Spearman {report['spearman']:.4f}")
            return
        if mode == "pilot":
            report = run_pilot(judge, dataset, cache_folder, args.out, limit=args.limit, **common)
            mean = report["mean_s_per_image"]
            print(f"pilot: {'n/a' if mean is None else f'{mean:.3f}'} s/image over {report['n_timed']} of "
                  f"{report['n_requested']} images; complete={report['complete']}; pass={report['pass']}")
            return
        if mode == "train":
            print(f"classes: {run_train(judge, dataset, cache_folder, args.out, pilot=args.pilot, bridge=args.bridge, **common)}")
            return
        splits = ("val",) if args.model in VAL_ONLY_MODELS else None  # None: val, test_id, test_ood (Step 3)
        counts = run_judge(judge, dataset, cache_folder, args.out, rules=rules,
                           inventory_root=args.repo / INVENTORY_ROOT, format_check=args.format_check, splits=splits)
        print(f"classes: {counts}")

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
