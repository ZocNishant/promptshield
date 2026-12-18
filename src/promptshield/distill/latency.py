"""Stage A latency: the student and the Qwen3-VL-4B teacher, timed by one script on the same GPU.

    python -m promptshield.distill.latency --student <attempt>/checkpoints/model.pt --teacher \\
        --dataset data/generated/v1 --out /content/latency/latency-a100.json --device cuda --commit <40 hex>
    uv run python -m promptshield.distill.latency --student model.pt --dataset data/generated/v1 \\
        --out latency-cpu.json --device cpu --threads 2 --commit <40 hex>   # the student on CPU, for the Space

Like test scoring, it refuses unless ``--commit`` is the clean checkout, on ``main`` fetched from the canonical URL,
with the pinned lock committed there (``distill.test_lock.check_on_main``).

Spec ``docs/specs/v2-distillation.md`` ("Latency"), with the protocol fixed in the pre-test lock
(``analysis.latency``): 200 test_id pages chosen with a seeded permutation, the 20 pages before them in
that permutation as warm-up, batch 1, wall-clock time with ``torch.cuda.synchronize()``. One page's time
runs from reading the PNG from local disk to the final score:

- **student:** read and decode the PNG, normalise (inside the model), the forward pass (bf16 autocast on
  CUDA, as in scoring), and the sigmoid of the image logit, read back to the host;
- **teacher:** read the PNG, the processor's chat template and image preprocessing, and ``generate`` with
  the frozen model, prompt and dtype until the first answer word (one new token, greedy); the score is
  P(Yes)/(P(Yes)+P(No)) from that token's logits, as in Step 3. This is the teacher's **time to first
  token**: Step 3 scoring itself ran a separate forward pass and a generation, so it is not the Step 3
  per-page cost. Before the teacher is loaded, its identity (revision, prompt, rules, dtype, ...) from
  this checkout must equal the frozen identity in the locked Step 3 prediction headers.

The student weights are the locked ``hard-s0`` ``model.pt`` (all arms share the architecture), checked
against the lock before they are loaded. The scores are not kept, and no metric is computed. The output
records p50, p90 and mean ms/page, the GPU, versions, batch size and the page selection. ``--out`` must be
on local disk (no-clobber publishing needs hard links, which Drive refuses); the notebook copies it to Drive.

Exit codes: 0 done; 1 internal failure; 2 refused.
"""

import hashlib
import io
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from promptshield import gpu as gpus
from promptshield.distill import test_lock
from promptshield.eval import cli
from promptshield.eval.bootstrap import seeded_rng
from promptshield.eval.dataset import SPLIT_FILE, load_eval_dataset
from promptshield.eval.predictions import REPO
from promptshield.eval.publish import publish_no_clobber

FORMAT = "promptshield-distill-latency/1"
TEACHER_METRIC = "time to first token"


def pick_pages(images, protocol: dict) -> tuple[list, list]:
    """Plain words: (warm-up pages, timed pages) from a seeded permutation of the split's images."""
    order = seeded_rng(protocol["selection_seed"]).permutation(len(images))
    need = protocol["warmup_pages"] + protocol["pages"]
    if len(images) < need:
        raise cli.InputError(f"{protocol['split']} has {len(images)} images; the protocol needs {need}")
    chosen = [images[i] for i in order[:need]]
    return chosen[:protocol["warmup_pages"]], chosen[protocol["warmup_pages"]:]


def summarise(ms: list[float]) -> dict:
    a = np.asarray(ms, dtype=float)
    return {"n": int(a.size), "p50_ms": float(np.percentile(a, 50)), "p90_ms": float(np.percentile(a, 90)),
            "mean_ms": float(a.mean()), "min_ms": float(a.min()), "max_ms": float(a.max())}


def time_pages(page_fn, warmup, timed, sync) -> list[float]:
    """Plain words: run ``page_fn`` on the warm-up pages untimed, then time each timed page alone."""
    for image in warmup:
        page_fn(image)
    sync()
    out = []
    for image in timed:
        sync()
        t0 = time.perf_counter()
        score = page_fn(image)
        sync()
        out.append((time.perf_counter() - t0) * 1000.0)
        if not np.isfinite(score):
            raise FloatingPointError(f"image {image.index}: non-finite score")
    return out


def student_fn(model, device: str, amp: bool):
    import torch

    from promptshield.train.run import _decode_eval

    def page(image) -> float:
        x = torch.from_numpy(_decode_eval(image.image_path))[None].to(device)
        with torch.no_grad(), torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp):
            logit, _ = model(x)
        return float(torch.sigmoid(logit.float().reshape(-1)[0]).item())

    return page


def teacher_fn(judge):
    import torch
    from PIL import Image

    from promptshield.baselines.qwen_judge import first_token_score

    def page(image) -> float:
        png = Path(image.image_path).read_bytes()
        with Image.open(io.BytesIO(png)) as im:
            picture = im.convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image", "image": picture},
                                                 {"type": "text", "text": judge.prompt}]}]
        inputs = judge.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                     return_dict=True, return_tensors="pt").to(judge.model.device)
        with torch.no_grad():
            out = judge.model.generate(**inputs, max_new_tokens=1, do_sample=False, output_logits=True,
                                       return_dict_in_generate=True)
        return first_token_score(out.logits[0][0].float().cpu().numpy(), judge.yes, judge.no)

    return page


def teacher_inputs(repo: Path) -> tuple[str, str, str]:
    """Plain words: (revision, prompt, rules SHA-256) of Qwen3-VL-4B from this checkout."""
    from promptshield.baselines.judge_output import RULES_FILE
    from promptshield.baselines.qwen_judge import MODEL_ID, PROMPT_FILE, read_revision

    prompt = (repo / PROMPT_FILE).read_text(encoding="utf-8")
    rules_sha = hashlib.sha256((repo / RULES_FILE).read_bytes()).hexdigest()
    return read_revision(repo, MODEL_ID), prompt, rules_sha


def check_teacher_identity(lock: dict, repo: Path) -> dict:
    """Plain words: the teacher this checkout would load is the locked Step 3 one; refuse otherwise."""
    from promptshield.baselines.qwen_judge import frozen_protocol

    locked = test_lock.locked_teacher_frozen(lock, repo)
    here = frozen_protocol(*teacher_inputs(repo))
    if here != locked:
        diff = sorted(k for k in set(here) | set(locked) if here.get(k) != locked.get(k))
        raise cli.InputError(f"the teacher in this checkout differs from the locked Step 3 identity in {diff}")
    return locked


def load_teacher(repo: Path):
    from promptshield.baselines.qwen_judge import MODEL_ID, make_judge

    return make_judge(*teacher_inputs(repo), "cuda", MODEL_ID)


def measure(student: Path, dataset_root: Path, device: str, *, teacher: bool, threads: int | None, lock: dict,
            commit: str, split_file: Path = Path(SPLIT_FILE), repo: Path = REPO) -> dict:
    import torch

    from promptshield.distill.score_test import check_dataset, load_weights
    from promptshield.spike.run import environment

    on_main = test_lock.check_on_main(commit)
    protocol = lock["analysis"]["latency"]
    run = protocol["student_run"]
    try:
        dev = gpus.describe(device)
    except gpus.UnsupportedGPU as exc:
        raise cli.InputError(f"unsupported device: {exc}") from None
    cuda = dev["device"].startswith("cuda")
    if teacher and not cuda:
        raise cli.InputError("the teacher is timed on CUDA only (spec: same Colab GPU as the student)")
    locked_teacher = check_teacher_identity(lock, Path(repo)) if teacher else None
    if threads is not None:
        if threads < 1:
            raise cli.InputError("--threads must be >= 1")
        torch.set_num_threads(threads)
    dataset = load_eval_dataset(dataset_root, split_file=split_file, repo=repo)
    check_dataset(lock, dataset)
    warmup, timed = pick_pages(dataset.split(protocol["split"]), protocol)
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    model = load_weights(student, lock["runs"][run]["weights_sha256"], dev["device"])
    result = {"format": FORMAT, "lock_sha256": test_lock.LOCK_SHA256, "on_main": on_main, "protocol": protocol,
              "device": dev,
              "environment": environment(dev), "torch_threads": torch.get_num_threads(), "batch_size": 1,
              "timed_indices": [i.index for i in timed], "warmup_indices": [i.index for i in warmup],
              "measured_at": datetime.now(UTC).isoformat(timespec="seconds")}
    result["student"] = {"run": run, "weights_sha256": lock["runs"][run]["weights_sha256"], "amp": cuda,
                         **summarise(time_pages(student_fn(model, dev["device"], cuda), warmup, timed, sync))}
    del model
    if teacher:
        judge = load_teacher(Path(repo))
        if judge.frozen() != locked_teacher:
            raise cli.InputError("the loaded teacher's identity is not the locked Step 3 one")
        result["teacher"] = {**judge.frozen(), "metric": TEACHER_METRIC,
                             "timed_path": "PNG read + chat template + generate(max_new_tokens=1)",
                             **summarise(time_pages(teacher_fn(judge), warmup, timed, sync))}
    return result


def main(argv: list[str] | None = None) -> int:
    def body() -> None:
        p = cli.parser("python -m promptshield.distill.latency", "Stage A latency: student and teacher, same GPU.")
        p.add_argument("--student", type=Path, required=True, help="the locked hard-s0 model.pt")
        p.add_argument("--teacher", action="store_true", help="also time Qwen3-VL-4B (CUDA only)")
        p.add_argument("--dataset", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True, help="the latency JSON (never overwritten)")
        p.add_argument("--device", default="cuda")
        p.add_argument("--threads", type=int, default=None, help="torch CPU threads (the spec's CPU number: 2)")
        p.add_argument("--split-file", type=Path, default=Path(SPLIT_FILE))
        p.add_argument("--commit", required=True, help="the checked-out commit; must be on the canonical main")
        args = p.parse_args(argv)
        lock = test_lock.load_lock()
        if args.out.exists() or args.out.is_symlink():
            raise cli.InputError(f"{args.out} already exists; latency results are never overwritten")
        result = measure(args.student, args.dataset, args.device, teacher=args.teacher, threads=args.threads,
                         lock=lock, commit=args.commit, split_file=args.split_file)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        try:
            publish_no_clobber(args.out, (json.dumps(result, indent=1, sort_keys=True, default=str) + "\n").encode())
        except FileExistsError:
            raise cli.InputError(f"{args.out} already exists; latency results are never overwritten") from None
        s = result["student"]
        line = f"student p50 {s['p50_ms']:.1f} ms"
        if "teacher" in result:
            line += f"; teacher {TEACHER_METRIC} p50 {result['teacher']['p50_ms']:.1f} ms"
        print(f"{line}; wrote {args.out}")

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
