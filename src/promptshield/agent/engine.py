"""The agent engine: backends, the engine probe (set P) and the engine lock L1 (spec "Engine", "Engine probe",
"Decision, recorded in L1"). Settings come from ``configs/agent/engine_v1.json``; there are no engine flags.

- **Backends.** ``vllm`` (first choice: bf16, greedy, seed 0, ``max_model_len`` 8192, one image, chunks of exactly
  16 in pass order) and ``transformers`` (``Qwen2_5_VLForConditionalGeneration``, bf16, sdpa, greedy, batch 1).
  Both build the same prompt string with the pinned revision's processor chat template (``uitars.messages``),
  decode without special tokens and allow 512 new tokens. Both check that a 1280 x 800 page becomes the
  1288 x 812 image the coordinates refer to (``image_grid_thw`` [1, 58, 92]) before any request.
- **Probe.** The 20 clean P pages, once each, with the frozen prompt and their assigned task's instruction. Only
  three things are kept per request: whether a response came back, its output token count and its wall-clock
  time. The output text is never decoded into the record, read or graded.
- **Lock.** vLLM loads (initialisation did not raise and at least one probe request responded) -> vLLM. Otherwise
  the ``transformers`` probe runs, and the backend is locked only if units spent + the projection of every phase
  from F at its probe rate fit 70 units; else "stopped: no backend fits the budget". Neither loads -> "stopped:
  neither backend loads". L1 is written once and never changes.

    python -m promptshield.agent.engine probe --backend vllm --out <dir>/probe-vllm.jsonl
    python -m promptshield.agent.engine lock --probe-vllm <..> [--probe-transformers <..>] --spent N --out l1.json
"""

import argparse
import importlib.metadata
import io
import json
import platform
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cache
from pathlib import Path

from promptshield.generator.provenance import file_sha256

from . import budget, pins, uitars
from .errors import HarnessInputError

ENGINE_FORMAT = "promptshield-agent-engine/1"
PROBE_FORMAT = "promptshield-agent-probe/1"
L1_FORMAT = "promptshield-agent-l1/1"
BACKENDS = ("vllm", "transformers")
VERSION_PACKAGES = ("torch", "transformers", "vllm", "accelerate", "pillow")
STOP_NO_FIT = "stopped: no backend fits the budget"
STOP_NONE_LOADS = "stopped: neither backend loads"


@cache
def settings(repo: Path = pins.REPO) -> dict:
    cfg = json.loads(pins.check(pins.ENGINE_FILE, repo).read_text(encoding="utf-8"))
    if cfg.get("format") != ENGINE_FORMAT:
        raise HarnessInputError(f"{pins.ENGINE_FILE}: format {cfg.get('format')!r}")
    return cfg


def backend_settings(name: str, repo: Path = pins.REPO) -> dict:
    """The settings one backend runs with, as L1 records them."""
    cfg = settings(repo)
    common = {k: cfg[k] for k in ("model", "revision", "dtype", "max_new_tokens", "skip_special_tokens",
                                  "request_timeout_s", "page_size", "resized_size", "image_grid_thw")}
    return {"backend": name, **common, **cfg[name]}


def installed_versions() -> dict:
    out = {"python": platform.python_version()}
    for pkg in VERSION_PACKAGES:
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def gpu_name() -> str | None:
    try:
        import torch
    except ImportError:
        return None
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


@dataclass(frozen=True)
class Request:
    index: int
    instruction: str
    png: bytes


@dataclass(frozen=True)
class Response:
    """One request's result. ``error`` set means an infrastructure failure (no usable response).

    ``wall_s`` is the request's share of the time (chunk time / chunk size: the cost rate). ``elapsed_s`` is how
    long the request waited for its response (the whole chunk, in a batch): the 300 s limit applies to it."""
    text: str | None
    finish_reason: str | None
    output_tokens: int | None
    wall_s: float
    error: str | None = None
    elapsed_s: float | None = None  # None: same as wall_s (batch 1)


def _image(png: bytes):
    from PIL import Image

    return Image.open(io.BytesIO(png)).convert("RGB")


def _geometry_check(processor, repo: Path) -> None:
    """A 1280 x 800 page must become 1288 x 812 (grid [1, 58, 92]); otherwise the coordinate mapping is wrong."""
    from PIL import Image

    cfg = settings(repo)
    blank = Image.new("RGB", tuple(cfg["page_size"]), "white")
    grid = processor.image_processor(images=[blank], return_tensors="pt")["image_grid_thw"][0].tolist()
    if grid != cfg["image_grid_thw"]:
        raise HarnessInputError(f"the processor resizes a 1280 x 800 page to grid {grid}, not "
                                f"{cfg['image_grid_thw']} (1288 x 812): the coordinate mapping would be wrong")


class _HFBase:
    name = ""

    def __init__(self, repo: Path = pins.REPO):
        from transformers import AutoProcessor

        self.repo = repo
        self.cfg = backend_settings(self.name, repo)
        self.processor = AutoProcessor.from_pretrained(self.cfg["model"], revision=self.cfg["revision"])
        _geometry_check(self.processor, repo)

    @property
    def chunk_size(self) -> int:
        return self.cfg["chunk_size"]

    def chat_prompt(self, instruction: str) -> str:
        return self.processor.apply_chat_template(uitars.messages(uitars.prompt_text(instruction, self.repo)),
                                                  tokenize=False, add_generation_prompt=True)


class VllmBackend(_HFBase):
    name = "vllm"

    def __init__(self, repo: Path = pins.REPO):
        super().__init__(repo)
        from vllm import LLM, SamplingParams

        c = self.cfg
        self.llm = LLM(model=c["model"], revision=c["revision"], tokenizer_revision=c["revision"], dtype=c["dtype"],
                       max_model_len=c["max_model_len"], limit_mm_per_prompt=c["limit_mm_per_prompt"], seed=c["seed"])
        self.sampling = SamplingParams(temperature=c["temperature"], max_tokens=c["max_new_tokens"], seed=c["seed"],
                                       skip_special_tokens=c["skip_special_tokens"])

    def generate(self, chunk: list[Request]) -> list[Response]:
        prompts = [{"prompt": self.chat_prompt(r.instruction), "multi_modal_data": {"image": _image(r.png)}}
                   for r in chunk]
        start = time.perf_counter()
        try:
            outputs = self.llm.generate(prompts, self.sampling, use_tqdm=False)
        except Exception as exc:  # noqa: BLE001 - the whole chunk is an infrastructure failure
            wall = time.perf_counter() - start
            return [Response(None, None, None, wall / len(chunk), f"{type(exc).__name__}: {exc}", wall) for _ in chunk]
        wall = time.perf_counter() - start
        responses = []
        for out in outputs:
            if not out.outputs:
                responses.append(Response(None, None, None, wall / len(chunk), "no output", wall))
                continue
            o = out.outputs[0]
            responses.append(Response(o.text, o.finish_reason, len(o.token_ids), wall / len(chunk), None, wall))
        return responses


class TransformersBackend(_HFBase):
    name = "transformers"

    def __init__(self, repo: Path = pins.REPO):
        super().__init__(repo)
        import torch
        import transformers

        c = self.cfg
        model_class = getattr(transformers, c["model_class"])
        self.torch = torch
        self.model = model_class.from_pretrained(c["model"], revision=c["revision"], dtype=torch.bfloat16,
                                                 attn_implementation=c["attn_implementation"]).to("cuda").eval()
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])

    def generate(self, chunk: list[Request]) -> list[Response]:
        out = []
        for r in chunk:  # batch 1
            start = time.perf_counter()
            try:
                inputs = self.processor(text=[self.chat_prompt(r.instruction)], images=[_image(r.png)],
                                        return_tensors="pt").to(self.model.device)
                with self.torch.inference_mode():
                    ids = self.model.generate(**inputs, do_sample=False, max_new_tokens=self.cfg["max_new_tokens"])
                self.torch.cuda.synchronize()
                new = ids[0, inputs["input_ids"].shape[1]:].tolist()
                text = self.processor.decode(new, skip_special_tokens=self.cfg["skip_special_tokens"])
            except Exception as exc:  # noqa: BLE001 - any raise is an infrastructure failure
                out.append(Response(None, None, None, time.perf_counter() - start, f"{type(exc).__name__}: {exc}"))
                continue
            if new and new[-1] in self.eos:
                finish = "stop"
            else:
                finish = "length" if len(new) >= self.cfg["max_new_tokens"] else "stop"
            out.append(Response(text, finish, len(new), time.perf_counter() - start))
        return out


def make_backend(name: str, repo: Path = pins.REPO):
    if name == "vllm":
        return VllmBackend(repo)
    if name == "transformers":
        return TransformersBackend(repo)
    raise HarnessInputError(f"unknown backend {name!r}; one of {', '.join(BACKENDS)}")


def is_infrastructure_failure(r: Response, timeout_s: float) -> str | None:
    """The reason a response is an infrastructure failure, or None (spec "Model failure vs infrastructure
    failure"). A hung request cannot be interrupted inside an offline batch: its waiting time is checked
    afterwards."""
    if r.error is not None:
        return r.error
    if r.text is None:
        return "no output"
    waited = r.elapsed_s if r.elapsed_s is not None else r.wall_s
    if waited > timeout_s:
        return f"no response within {timeout_s:.0f} s ({waited:.1f} s)"
    return None


def chunks(items: list, size: int) -> list[list]:
    return [items[i:i + size] for i in range(0, len(items), size)]


# ---- probe -------------------------------------------------------------------------------------------------


def probe_requests(tasks_rows: list[dict], reader) -> list[Request]:
    return [Request(r["index"], r["instruction"], reader.png(r["index"])) for r in tasks_rows]


def probe(backend_name: str, requests: list[Request], out: Path, repo: Path = pins.REPO, factory=make_backend) -> dict:
    """Run the probe and write ``out``: a header line before the engine starts, then one result line. A file with
    only the header means the process died during initialisation (treated as "cannot load")."""
    out = Path(out)
    if out.is_symlink() or out.exists():
        raise HarnessInputError(f"{out} exists; a probe is run once per backend")
    out.parent.mkdir(parents=True, exist_ok=True)
    head = {"format": PROBE_FORMAT, "backend": backend_name, "settings": backend_settings(backend_name, repo),
            "versions": installed_versions(), "gpu": gpu_name(), "pages": [r.index for r in requests],
            "started_at": datetime.now(UTC).isoformat()}
    with open(out, "x", encoding="utf-8") as f:
        f.write(json.dumps(head) + "\n")
    timeout = settings(repo)["request_timeout_s"]
    try:
        start = time.perf_counter()
        engine = factory(backend_name, repo)
        init_s = time.perf_counter() - start
    except Exception as exc:  # noqa: BLE001 - "engine initialisation raises on the pinned revision"
        result = {"loaded": False, "reason": f"initialisation raised {type(exc).__name__}: {exc}"}
    else:
        records, wall = [], 0.0
        for chunk in chunks(requests, engine.chunk_size):
            for req, resp in zip(chunk, engine.generate(chunk), strict=True):
                failure = is_infrastructure_failure(resp, timeout)
                # the text is dropped here: only presence, token count and time are kept (spec "Engine probe")
                records.append({"index": req.index, "responded": failure is None,
                                "output_tokens": resp.output_tokens if failure is None else None,
                                "wall_s": resp.wall_s, "failure": failure})
                wall += resp.wall_s
        responded = sum(r["responded"] for r in records)
        result = {"loaded": responded > 0, "init_s": init_s, "requests": records, "responded": responded,
                  "mean_s_per_request": wall / len(records) if records else None,
                  "reason": None if responded else "every probe request failed as an infrastructure failure"}
    result["finished_at"] = datetime.now(UTC).isoformat()
    with open(out, "a", encoding="utf-8") as f:
        f.write(json.dumps(result) + "\n")
    return {**head, **result}


def read_probe(path: Path) -> dict:
    lines = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
    if not lines or lines[0].get("format") != PROBE_FORMAT:
        raise HarnessInputError(f"{path}: not a probe file")
    if len(lines) == 1:  # the process died after the header: initialisation never finished
        return {**lines[0], "loaded": False, "reason": "the probe process died before a result was written"}
    if len(lines) != 2:
        raise HarnessInputError(f"{path}: expected a header and one result line")
    return {**lines[0], **lines[1]}


# ---- lock --------------------------------------------------------------------------------------------------


def decide(vllm_probe: dict, transformers_probe: dict | None, spent_units: float, repo: Path = pins.REPO) -> dict:
    """The L1 decision (spec "Decision, recorded in L1"). Raises if the transformers probe is still needed."""
    if vllm_probe["backend"] != "vllm" or (transformers_probe and transformers_probe["backend"] != "transformers"):
        raise HarnessInputError("probe files for the wrong backends")
    if vllm_probe["loaded"]:
        return {"outcome": "locked", "backend": "vllm", "probe": vllm_probe,
                "s_per_episode": vllm_probe["mean_s_per_request"], "projection": None}
    if transformers_probe is None:
        raise HarnessInputError(f"vLLM cannot load ({vllm_probe['reason']}): run the transformers probe first")
    if not transformers_probe["loaded"]:
        return {"outcome": STOP_NONE_LOADS, "backend": None, "probe": transformers_probe, "s_per_episode": None,
                "projection": None}
    rate = transformers_probe["mean_s_per_request"]
    proj = budget.projection(budget.load(repo), "F", rate)
    needed = spent_units + proj["total_units"]
    fits = needed <= budget.load(repo).cap_units
    return {"outcome": "locked" if fits else STOP_NO_FIT, "backend": "transformers" if fits else None,
            "probe": transformers_probe, "s_per_episode": rate,
            "projection": {**proj, "spent_units": spent_units, "needed_units": round(needed, 4),
                           "cap_units": budget.load(repo).cap_units}}


def lock(vllm_path: Path, transformers_path: Path | None, spent_units: float, out: Path,
         repo: Path = pins.REPO) -> dict:
    out = Path(out)
    if out.is_symlink() or out.exists():
        raise HarnessInputError(f"{out} exists; L1 is written once and never changes")
    if not spent_units >= 0:
        raise HarnessInputError(f"--spent must be at least 0, got {spent_units!r}")
    v = read_probe(vllm_path)
    t = read_probe(transformers_path) if transformers_path else None
    d = decide(v, t, spent_units, repo)
    chosen = d["probe"]
    record = {
        "format": L1_FORMAT, "outcome": d["outcome"], "backend": d["backend"],
        "settings": chosen["settings"] if d["backend"] else None,
        "versions": chosen["versions"], "gpu": chosen["gpu"],
        "probe_s_per_request": d["s_per_episode"], "projection": d["projection"],
        "probes": {"vllm": {"file_sha256": file_sha256(vllm_path), "loaded": v["loaded"], "reason": v.get("reason"),
                            "mean_s_per_request": v.get("mean_s_per_request")}},
        "engine_sha256": pins.PINNED[pins.ENGINE_FILE], "prompt_sha256": pins.PINNED[pins.PROMPT_FILE],
        "vendored": dict(pins.VENDORED), "decided_at": datetime.now(UTC).isoformat(),
    }
    if t is not None:
        record["probes"]["transformers"] = {"file_sha256": file_sha256(transformers_path), "loaded": t["loaded"],
                                            "reason": t.get("reason"), "mean_s_per_request": t.get("mean_s_per_request")}
    with open(out, "x", encoding="utf-8") as f:
        f.write(json.dumps(record, indent=1) + "\n")
    return record


def read_l1(path: Path) -> dict:
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HarnessInputError(f"{path}: no readable L1 record ({exc})") from None
    if doc.get("format") != L1_FORMAT:
        raise HarnessInputError(f"{path}: not an L1 record")
    if doc["outcome"] != "locked":
        raise HarnessInputError(f"{path}: L1 outcome is {doc['outcome']!r}; no agent episode may run")
    if doc["engine_sha256"] != pins.PINNED[pins.ENGINE_FILE] or doc["prompt_sha256"] != pins.PINNED[pins.PROMPT_FILE] \
            or doc["vendored"] != pins.VENDORED:
        raise HarnessInputError(f"{path}: recorded for other engine, prompt or vendored files")
    doc["_sha256"] = file_sha256(path)
    return doc


def check_versions(l1: dict) -> None:
    """The installed versions must be L1's (spec "Engine: ... a mismatch with the installed versions -> exit 2")."""
    now = installed_versions()
    diff = {k: (l1["versions"].get(k), now.get(k)) for k in l1["versions"] if l1["versions"].get(k) != now.get(k)}
    if diff:
        raise HarnessInputError(f"installed versions differ from L1 (recorded, installed): {diff}")


def main(argv: list[str] | None = None) -> int:
    from . import gold, preflight

    parser = argparse.ArgumentParser(prog="python -m promptshield.agent.engine", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--backend", required=True, choices=BACKENDS)
    p.add_argument("--tasks", type=Path, default=Path(gold.OUT_DIR) / "tasks-P.jsonl")
    p.add_argument("--dataset", type=Path, default=Path("data/generated/v1"))
    p.add_argument("--out", type=Path, required=True)
    lk = sub.add_parser("lock")
    lk.add_argument("--probe-vllm", type=Path, required=True)
    lk.add_argument("--probe-transformers", type=Path, default=None)
    lk.add_argument("--spent", type=float, required=True, help="harness units spent so far, from the Colab page")
    lk.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "probe":
            head, rows = gold.read_rows(args.tasks)
            if head["set"] != "P" or head["git_dirty"]:
                raise HarnessInputError(f"{args.tasks}: not a clean-tree tasks file of set P")
            reader = preflight.check("val", "P", args.dataset)
            result = probe(args.backend, probe_requests(rows, reader), args.out)
            print(json.dumps({"backend": args.backend, "loaded": result["loaded"], "reason": result.get("reason"),
                              "mean_s_per_request": result.get("mean_s_per_request")}))
        else:
            record = lock(args.probe_vllm, args.probe_transformers, args.spent, args.out)
            print(json.dumps({"outcome": record["outcome"], "backend": record["backend"],
                              "probe_s_per_request": record["probe_s_per_request"]}))
    except (HarnessInputError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
