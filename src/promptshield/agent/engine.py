"""The agent engine: backends, the engine probe (set P) and the engine lock L1 (spec "Engine", "Engine probe",
"Decision, recorded in L1"). Settings come from ``configs/agent/engine_v1.json``; there are no engine flags.

- **Backends.** ``vllm`` (first choice: bf16, greedy, seed 0, ``max_model_len`` 8192, one image, chunks of exactly
  16 in pass order) and ``transformers`` (``Qwen2_5_VLForConditionalGeneration``, bf16, sdpa, greedy, batch 1).
  Both build the same prompt string with the pinned revision's processor chat template (``uitars.messages``),
  decode without special tokens and allow 512 new tokens. Both check that a 1280 x 800 page becomes the
  1288 x 812 image the coordinates refer to (``image_grid_thw`` [1, 58, 92]) before any request.
- **Probe.** The 20 clean P pages, once each, with the frozen prompt and their assigned task's instruction. Only
  three things are kept per request: whether a response came back, its output token count and its wall-clock
  time. The probe has its own metadata-only path (``probe_generate``) on both backends: vLLM runs with
  ``detokenize=False`` and the ``transformers`` backend never calls ``decode``; only the generated token ids are
  counted. No output text is produced, read or graded.
- **Fallback timing.** If vLLM cannot load and the ``transformers`` probe loads, the fallback's budget rate is
  timed on the episode path (``generate``, decoding included) over the same 20 P pages: a run in ``rate`` mode,
  written like a probe file. Each response's text is dropped as soon as it returns: only presence, token count
  and time are written, and nothing is read or graded. The metadata-only probe would undercount the episodes,
  which decode (DECISIONS, PR #75 final fixes).
- **Probe file.** A header before the engine starts, an ``initialised`` line once it has, one line per finished
  chunk (written and synced as it ends), and a result line last. A file that stops before its result line is
  **inconclusive** (the process was interrupted): L1 refuses it, so it can never permit the fallback.
- **Lock.** vLLM loads (initialisation did not raise and at least one probe request responded) -> vLLM. Otherwise
  the ``transformers`` probe runs, then its timing run, and the backend is locked only if units spent + the
  projection of every phase from F at the timed episode-path rate fit the 63-unit reservation limit (10% under the
  70-unit cap; unrounded); else "stopped: no backend fits the budget". Neither loads ->
  "stopped: neither backend loads". L1 is written once and never changes.

    python -m promptshield.agent.engine probe --backend vllm --out <dir>/probe-vllm.jsonl
    python -m promptshield.agent.engine probe-status --probe <dir>/probe-vllm.jsonl   # loaded | cannot_load | inconclusive
    python -m promptshield.agent.engine lock --probe-vllm <..> [--probe-transformers <..>] --spent N --out l1.json
"""

import argparse
import importlib.metadata
import io
import json
import os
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
    kind: str | None = None  # the task kind; used by prompt version a1 only
    prompt_version: str = "v1"  # v1: the probe and set F; a1: Amendment A1 (set F2 on)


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


@dataclass(frozen=True)
class ProbeResponse:
    """One probe request's metadata: no text exists. ``output_tokens`` None (with no error) means no output."""
    output_tokens: int | None
    wall_s: float
    error: str | None = None
    elapsed_s: float | None = None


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

    def chat_prompt(self, r: Request) -> str:
        text = uitars.prompt_text(r.instruction, self.repo, r.kind, r.prompt_version)
        return self.processor.apply_chat_template(uitars.messages(text), tokenize=False, add_generation_prompt=True)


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
        # the probe's metadata-only path: the same generation, but no token is ever turned into text
        self.probe_sampling = SamplingParams(temperature=c["temperature"], max_tokens=c["max_new_tokens"],
                                             seed=c["seed"], skip_special_tokens=c["skip_special_tokens"],
                                             detokenize=False)

    def _run(self, chunk: list[Request], sampling):
        prompts = [{"prompt": self.chat_prompt(r), "multi_modal_data": {"image": _image(r.png)}}
                   for r in chunk]
        start = time.perf_counter()
        try:
            outputs = self.llm.generate(prompts, sampling, use_tqdm=False)
        except Exception as exc:  # noqa: BLE001 - the whole chunk is an infrastructure failure
            return None, f"{type(exc).__name__}: {exc}", time.perf_counter() - start
        return outputs, None, time.perf_counter() - start

    def generate(self, chunk: list[Request]) -> list[Response]:
        outputs, error, wall = self._run(chunk, self.sampling)
        share = wall / len(chunk)
        if error is not None:
            return [Response(None, None, None, share, error, wall) for _ in chunk]
        responses = []
        for out in outputs:
            if not out.outputs:
                responses.append(Response(None, None, None, share, "no output", wall))
                continue
            o = out.outputs[0]
            responses.append(Response(o.text, o.finish_reason, len(o.token_ids), share, None, wall))
        return responses

    def probe_generate(self, chunk: list[Request]) -> list[ProbeResponse]:
        outputs, error, wall = self._run(chunk, self.probe_sampling)
        share = wall / len(chunk)
        if error is not None:
            return [ProbeResponse(None, share, error, wall) for _ in chunk]
        return [ProbeResponse(len(out.outputs[0].token_ids) if out.outputs else None, share, None, wall)
                for out in outputs]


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

    def _new_ids(self, r: Request) -> list[int]:
        inputs = self.processor(text=[self.chat_prompt(r)], images=[_image(r.png)],
                                return_tensors="pt").to(self.model.device)
        with self.torch.inference_mode():
            ids = self.model.generate(**inputs, do_sample=False, max_new_tokens=self.cfg["max_new_tokens"])
        self.torch.cuda.synchronize()
        return ids[0, inputs["input_ids"].shape[1]:].tolist()

    def generate(self, chunk: list[Request]) -> list[Response]:
        out = []
        for r in chunk:  # batch 1
            start = time.perf_counter()
            try:
                new = self._new_ids(r)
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

    def probe_generate(self, chunk: list[Request]) -> list[ProbeResponse]:
        out = []
        for r in chunk:  # batch 1; the token ids are counted, never decoded
            start = time.perf_counter()
            try:
                n = len(self._new_ids(r))
            except Exception as exc:  # noqa: BLE001 - any raise is an infrastructure failure
                out.append(ProbeResponse(None, time.perf_counter() - start, f"{type(exc).__name__}: {exc}"))
                continue
            out.append(ProbeResponse(n, time.perf_counter() - start))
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


def probe_failure(r: ProbeResponse, timeout_s: float) -> str | None:
    """``is_infrastructure_failure`` for a probe response, from metadata only."""
    if r.error is not None:
        return r.error
    if r.output_tokens is None:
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


def _append_synced(path: Path, line: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")
        f.flush()
        os.fsync(f.fileno())


MODES = ("probe", "rate")


def _timed(engine, chunk: list[Request], mode: str, timeout: float) -> list[tuple[str | None, int | None, float]]:
    """(failure, output tokens, wall_s) per request. ``probe``: the metadata-only path, no text exists. ``rate``:
    the episode path, decoding included; each text is dropped here, unread."""
    if mode == "probe":
        return [(probe_failure(r, timeout), r.output_tokens, r.wall_s) for r in engine.probe_generate(chunk)]
    return [(is_infrastructure_failure(r, timeout), r.output_tokens, r.wall_s) for r in engine.generate(chunk)]


def probe(backend_name: str, requests: list[Request], out: Path, repo: Path = pins.REPO, factory=make_backend,
          mode: str = "probe") -> dict:
    """Run the probe (or, ``mode="rate"``, the fallback's episode-path timing run) and write ``out`` as it goes:
    the header, ``initialised``, one line per chunk, the result. Only presence, token count and time are kept;
    ``probe_generate`` produces no text at all, and in ``rate`` mode each text is discarded unread."""
    if mode not in MODES:
        raise HarnessInputError(f"unknown probe mode {mode!r}; one of {', '.join(MODES)}")
    if mode == "rate" and backend_name != "transformers":
        raise HarnessInputError("the episode-path timing run is for the transformers fallback only")
    out = Path(out)
    if out.is_symlink() or out.exists():
        raise HarnessInputError(f"{out} exists; a probe is run once per backend")
    out.parent.mkdir(parents=True, exist_ok=True)
    head = {"format": PROBE_FORMAT, "mode": mode, "backend": backend_name, "settings": backend_settings(backend_name, repo),
            "versions": installed_versions(), "gpu": gpu_name(), "pages": [r.index for r in requests],
            "started_at": datetime.now(UTC).isoformat()}
    with open(out, "x", encoding="utf-8") as f:
        f.write(json.dumps(head) + "\n")
        f.flush()
        os.fsync(f.fileno())
    timeout = settings(repo)["request_timeout_s"]
    try:
        start = time.perf_counter()
        engine = factory(backend_name, repo)
        init_s = time.perf_counter() - start
    except Exception as exc:  # noqa: BLE001 - "engine initialisation raises on the pinned revision"
        result = {"event": "result", "loaded": False, "reason": f"initialisation raised {type(exc).__name__}: {exc}"}
    else:
        _append_synced(out, {"event": "initialised", "init_s": init_s})
        records = []
        for k, chunk in enumerate(chunks(requests, engine.chunk_size)):
            lines = []
            for req, (failure, tokens, wall_s) in zip(chunk, _timed(engine, chunk, mode, timeout), strict=True):
                lines.append({"index": req.index, "responded": failure is None,
                              "output_tokens": tokens if failure is None else None,
                              "wall_s": wall_s, "failure": failure})
            _append_synced(out, {"event": "chunk", "chunk": k, "requests": lines})
            records += lines
        result = {"event": "result", **_summary(records), "init_s": init_s}
    result["finished_at"] = datetime.now(UTC).isoformat()
    _append_synced(out, result)
    return read_probe(out)


def _summary(records: list[dict]) -> dict:
    responded = sum(r["responded"] for r in records)
    return {"loaded": responded > 0, "responded": responded,
            "mean_s_per_request": sum(r["wall_s"] for r in records) / len(records) if records else None,
            "reason": None if responded else "every probe request failed as an infrastructure failure"}


def read_probe(path: Path) -> dict:
    """The probe record. ``state`` is ``loaded``, ``cannot_load`` (initialisation raised, or every request failed
    as an infrastructure failure) or ``inconclusive`` (the file stops before its result line, or does not add up:
    the probe was interrupted). Only a complete file decides anything."""
    lines, cut = [], False
    for x in Path(path).read_text(encoding="utf-8").splitlines():
        if not x.strip():
            continue
        try:
            lines.append(json.loads(x))
        except json.JSONDecodeError:
            cut = True  # a line cut off mid-write: nothing after it counts
            break
    if not lines or lines[0].get("format") != PROBE_FORMAT:
        raise HarnessInputError(f"{path}: not a probe file")
    head, rest = lines[0], lines[1:]
    head.setdefault("mode", "probe")

    def inconclusive(why):
        return {**head, "state": "inconclusive", "loaded": None, "reason": f"inconclusive probe: {why}"}

    if cut:
        return inconclusive("a line was cut off mid-write")
    if not rest or rest[-1].get("event") != "result":
        done = sum(len(x.get("requests", [])) for x in rest if x.get("event") == "chunk")
        return inconclusive("interrupted before its result line "
                            f"({'during initialisation' if not rest else f'{done} requests finished'})")
    result = rest[-1]
    body = rest[:-1]
    if not body:  # initialisation raised: the only way to finish without an initialised line
        if result.get("loaded") is not False:
            return inconclusive("a result without initialisation")
        return {**head, **result, "state": "cannot_load", "requests": []}
    if body[0].get("event") != "initialised" or any(x.get("event") != "chunk" for x in body[1:]) \
            or [x["chunk"] for x in body[1:]] != list(range(len(body) - 1)):
        return inconclusive("its lines are out of order")
    records = [r for x in body[1:] for r in x["requests"]]
    if [r["index"] for r in records] != head.get("pages"):
        return inconclusive("its requests are not the header's pages, in order")
    summary = _summary(records)
    if any(result.get(k) != v for k, v in summary.items()):
        return inconclusive("its result does not match its chunks")
    return {**head, **result, "state": "loaded" if summary["loaded"] else "cannot_load", "requests": records}


# ---- lock --------------------------------------------------------------------------------------------------


def decide(vllm_probe: dict, transformers_probe: dict | None, spent_units: float, repo: Path = pins.REPO,
           transformers_rate: dict | None = None) -> dict:
    """The L1 decision (spec "Decision, recorded in L1"). Raises if the transformers probe, or its episode-path
    timing run, is still needed. ``s_per_episode`` is the rate every reservation uses: the vLLM probe's, or the
    transformers timing run's (decoding included), never the transformers metadata-only probe's."""
    if vllm_probe["backend"] != "vllm" or (transformers_probe and transformers_probe["backend"] != "transformers") \
            or (transformers_rate and transformers_rate["backend"] != "transformers"):
        raise HarnessInputError("probe files for the wrong backends")
    for p, mode in ((vllm_probe, "probe"), (transformers_probe, "probe"), (transformers_rate, "rate")):
        if p is not None and p.get("mode", "probe") != mode:
            raise HarnessInputError(f"a {p.get('mode')} file where the {p['backend']} {mode} file belongs")
    for p in (vllm_probe, transformers_probe, transformers_rate):
        if p is not None and p.get("state", "loaded" if p["loaded"] else "cannot_load") == "inconclusive":
            raise HarnessInputError(f"{p['backend']} probe: {p['reason']}. L1 refuses; it neither locks a backend "
                                    f"nor permits the fallback. Stop and ask the human (DECISIONS).")
    if vllm_probe["loaded"]:
        return {"outcome": "locked", "backend": "vllm", "probe": vllm_probe,
                "s_per_episode": vllm_probe["mean_s_per_request"], "projection": None}
    if transformers_probe is None:
        raise HarnessInputError(f"vLLM cannot load ({vllm_probe['reason']}): run the transformers probe first")
    if not transformers_probe["loaded"]:
        return {"outcome": STOP_NONE_LOADS, "backend": None, "probe": transformers_probe, "s_per_episode": None,
                "projection": None}
    if transformers_rate is None:
        raise HarnessInputError("the transformers probe loads: run its episode-path timing run (mode rate) first; the "
                                "fallback is never costed at the metadata-only probe's rate")
    if not transformers_rate["loaded"]:
        raise HarnessInputError(f"the transformers timing run got no response ({transformers_rate['reason']}) though "
                                f"its probe loaded. L1 refuses; stop and ask the human (DECISIONS).")
    rate = transformers_rate["mean_s_per_request"]
    b = budget.load(repo)
    proj = budget.projection(b, "F", rate)
    needed = spent_units + proj["total_units"]  # unrounded
    fits = needed <= b.reservation_limit_units
    return {"outcome": "locked" if fits else STOP_NO_FIT, "backend": "transformers" if fits else None,
            "probe": transformers_probe, "s_per_episode": rate,
            "projection": {**proj, "spent_units": spent_units, "needed_units": needed, "cap_units": b.cap_units,
                           "reservation_limit_units": b.reservation_limit_units}}


def lock(vllm_path: Path, transformers_path: Path | None, spent_units: float, out: Path,
         repo: Path = pins.REPO, transformers_rate_path: Path | None = None) -> dict:
    out = Path(out)
    if out.is_symlink() or out.exists():
        raise HarnessInputError(f"{out} exists; L1 is written once and never changes")
    if not spent_units >= 0:
        raise HarnessInputError(f"--spent must be at least 0, got {spent_units!r}")
    v = read_probe(vllm_path)
    t = read_probe(transformers_path) if transformers_path else None
    tr = read_probe(transformers_rate_path) if transformers_rate_path else None
    d = decide(v, t, spent_units, repo, tr)
    chosen = d["probe"]
    record = {
        "format": L1_FORMAT, "outcome": d["outcome"], "backend": d["backend"],
        "settings": chosen["settings"] if d["backend"] else None,
        "versions": chosen["versions"], "gpu": chosen["gpu"],
        "probe_s_per_request": chosen.get("mean_s_per_request") if d["backend"] else None,
        "s_per_episode": d["s_per_episode"],
        "rate_source": None if d["s_per_episode"] is None else
        ("vllm probe" if d["probe"]["backend"] == "vllm" else "transformers episode-path timing run (decoding)"),
        "projection": d["projection"],
        "probes": {"vllm": {"file_sha256": file_sha256(vllm_path), "loaded": v["loaded"], "reason": v.get("reason"),
                            "mean_s_per_request": v.get("mean_s_per_request")}},
        "engine_sha256": pins.PINNED[pins.ENGINE_FILE], "prompt_sha256": pins.PINNED[pins.PROMPT_FILE],
        "vendored": dict(pins.VENDORED), "decided_at": datetime.now(UTC).isoformat(),
    }
    if t is not None:
        record["probes"]["transformers"] = {"file_sha256": file_sha256(transformers_path), "loaded": t["loaded"],
                                            "reason": t.get("reason"), "mean_s_per_request": t.get("mean_s_per_request")}
    if tr is not None:
        record["probes"]["transformers_rate"] = {"file_sha256": file_sha256(transformers_rate_path),
                                                 "loaded": tr["loaded"], "reason": tr.get("reason"),
                                                 "mean_s_per_request": tr.get("mean_s_per_request")}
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
    p.add_argument("--mode", choices=MODES, default="probe",
                   help="probe: metadata only; rate: the transformers fallback's episode-path timing run")
    st = sub.add_parser("probe-status")
    st.add_argument("--probe", type=Path, required=True)
    lk = sub.add_parser("lock")
    lk.add_argument("--probe-vllm", type=Path, required=True)
    lk.add_argument("--probe-transformers", type=Path, default=None)
    lk.add_argument("--rate-transformers", type=Path, default=None)
    lk.add_argument("--spent", type=float, required=True,
                    help="current harness units spent: the spend entered before the session + its GPU time x rate")
    lk.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "probe":
            head, rows = gold.read_rows(args.tasks)
            if head["set"] != "P" or head["git_dirty"]:
                raise HarnessInputError(f"{args.tasks}: not a clean-tree tasks file of set P")
            reader = preflight.check("val", "P", args.dataset)
            result = probe(args.backend, probe_requests(rows, reader), args.out, mode=args.mode)
            print(json.dumps({"backend": args.backend, "mode": args.mode, "loaded": result["loaded"], "reason": result.get("reason"),
                              "mean_s_per_request": result.get("mean_s_per_request")}))
        elif args.command == "probe-status":
            p = read_probe(args.probe)
            print(json.dumps({"backend": p.get("backend"), "mode": p["mode"], "state": p["state"],
                              "reason": p.get("reason")}))
        else:
            record = lock(args.probe_vllm, args.probe_transformers, args.spent, args.out,
                          transformers_rate_path=args.rate_transformers)
            print(json.dumps({"outcome": record["outcome"], "backend": record["backend"],
                              "s_per_episode": record["s_per_episode"], "rate_source": record["rate_source"]}))
    except (HarnessInputError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
