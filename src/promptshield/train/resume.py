"""Resumable training: snapshots of the whole training state every N updates, bound to the run's identity.

Plain words. A run that is cut off (a Colab disconnect) restarts from its newest complete snapshot as the
**same recipe resumed**: the identity, recipe and full training state are the ones of the run that was
cut off. On CPU the resumed run ends with exactly the weights of an uninterrupted run (tested). On CUDA
it is not bitwise reproducible, because ``cudnn.benchmark`` may pick other kernels in a new process (and
an uninterrupted CUDA run is not bitwise reproducible either), so no bit-identity is claimed there.

**What a snapshot holds:**
- the model weights and the AdamW state (moments and step counts);
- the learning-rate schedule's state: the base learning rates and the update count (the warmup+cosine
  factor is a pure function of the update number, ``train.run.lr_factor``);
- every RNG stream, taken after the update: torch CPU, the CUDA device's generator, NumPy's global and
  Python's ``random``. Restored from CPU byte tensors (``torch.set_rng_state`` and
  ``torch.cuda.set_rng_state`` need them on the CPU). Training draws its data randomness from local
  generators seeded per (seed, epoch, pair), so the global NumPy and Python streams are restored for
  completeness, not because the recipe reads them;
- the data-order position (the next update index into the seeded schedule), the micro-batch chosen
  on the first update (never probed again), the losses and log rows so far, and the elapsed time.

**Identity.** The SHA-256 of what decides the result: the caller's run identity (arm, seed, recipe,
teacher digest, dataset, spec, git commit, GPU model, library versions), the data identity (schedule,
pairs, targets) and the matched recipe in force (precision, cuDNN/TF32 settings). **All of it is
checked against the snapshots' meta files before any snapshot is loaded and before anything is
written**; any difference is refused (exit 2, the differing keys listed) and the resume folder is left
untouched. The recipe is checked again before every save. A finished run (``DONE.json``) is refused.

**On disk**, one generation per save, both files immutable once renamed into place:
- ``snap-<update>-<sha256>.json``: the meta (identity, update, the state file's SHA-256), written first;
- ``snap-<update>-<sha256>.pt``: the state, its SHA-256 in its name; then
- ``state.json``: a pointer to the newest generation, a hint for humans and the fast path.
A generation is complete when its meta parses and its state file's bytes hash to the recorded SHA-256.
A missing, torn or stale pointer falls back to the newest complete generation. The two newest complete
generations are kept, so an incomplete newest one still has a fallback. Temporary files have unique
names. The state is read once; those exact bytes are hashed and deserialized (``map_location="cpu"``,
``weights_only=True``: no pickled code).

**Single writer.** There is no lock on the resume folder: only one runtime may use a resume folder at a
time (one Colab VM per run). Two VMs on the same Drive folder are not supported.

**Completion.** ``DONE.json`` is written last, by ``python -m promptshield.train.resume finish``, only
after the final outputs have been copied off the VM and verified (the notebook runs it on the Drive copy):
the weights file hashes to the ``run.json`` record, ``run.json`` names this run's identity, and the
newest snapshot is the last update. Until then a rerun resumes from the last-update snapshot, which
needs no more updates and only re-scores.
"""

import hashlib
import io
import json
import os
import random
import sys
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

from promptshield.eval import cli

FORMAT = "promptshield-train-resume/2"
POINTER = "state.json"
DONE = "DONE.json"
KEEP = 2  # complete generations kept: the newest and one fallback
# environment keys that decide the numbers; the GPU's uuid and the CPU count change between Colab
# sessions on the same hardware and do not
ENV_KEYS = ("gpu", "device", "gpu_arch", "gpu_capability", "gpu_memory_bytes", "cuda", "cudnn", "python",
            "torch", "torchvision", "timm")
EXTRA_PACKAGES = ("numpy", "pillow")  # the data path: decoding, augmentation and the schedule


class ResumeRefused(cli.InputError):
    """A snapshot that does not belong to this run, a finished run, or an unusable resume folder. Exit 2."""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def env_identity(environment: dict) -> dict:
    return {**{k: environment.get(k) for k in ENV_KEYS}, **{k: _version(k) for k in EXTRA_PACKAGES}}


def _diff(saved: dict, now: dict) -> list[str]:
    return sorted(k for k in set(saved) | set(now) if saved.get(k) != now.get(k))


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".tmp-{uuid.uuid4().hex}-{path.name}")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


# --- RNG streams ----------------------------------------------------------------------------------------------------

def capture_rng(device: str) -> dict:
    """Every RNG stream, as CPU tensors and plain lists (loadable with ``weights_only=True``)."""
    import numpy as np
    import torch

    kind, keys, pos, has_gauss, gauss = np.random.get_state()
    version, state, py_gauss = random.getstate()
    cuda = torch.device(device).type == "cuda"
    return {"torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state(device).cpu() if cuda else None,
            "numpy": {"kind": kind, "keys": [int(k) for k in keys], "pos": int(pos), "has_gauss": int(has_gauss),
                      "gauss": float(gauss)},
            "python": {"version": int(version), "state": [int(s) for s in state], "gauss": py_gauss}}


def _cpu_bytes(t):
    import torch

    return t.detach().to(device="cpu", dtype=torch.uint8).contiguous()


def restore_rng(rng: dict, device: str) -> None:
    """Restore every stream; the torch states go back as CPU byte tensors, wherever they were loaded."""
    import numpy as np
    import torch

    torch.set_rng_state(_cpu_bytes(rng["torch_cpu"]))
    if rng.get("torch_cuda") is not None:
        torch.cuda.set_rng_state(_cpu_bytes(rng["torch_cuda"]), device)
    n = rng["numpy"]
    np.random.set_state((n["kind"], np.asarray(n["keys"], dtype=np.uint32), n["pos"], n["has_gauss"], n["gauss"]))
    p = rng["python"]
    random.setstate((p["version"], tuple(p["state"]), p["gauss"]))


def load_state_bytes(data: bytes) -> dict:
    """Deserialize a snapshot on the CPU (the model and optimizer loaders place their own tensors)."""
    import torch

    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


# --- the resume folder ----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Generation:
    meta_path: Path
    meta: dict

    @property
    def state_path(self) -> Path:
        return self.meta_path.with_suffix(".pt")

    @property
    def update(self) -> int:
        return int(self.meta["update"])

    def complete(self) -> bool:
        p = self.state_path
        return p.is_file() and _sha256_file(p) == self.meta.get("state_sha256")


def _read_meta(path: Path) -> dict | None:
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return meta if isinstance(meta, dict) and meta.get("format") == FORMAT else None


def generations(folder: Path) -> list[Generation]:
    """Every readable snapshot meta in ``folder``, newest first (complete or not)."""
    if not Path(folder).is_dir():
        return []
    out = [Generation(p, m) for p in Path(folder).glob("snap-*.json") if (m := _read_meta(p)) is not None]
    return sorted(out, key=lambda g: (g.update, g.meta.get("saved_at", "")), reverse=True)


def newest_complete(folder: Path) -> tuple[Generation | None, str]:
    """The pointer's generation if it is complete, else the newest complete one (and how it was found)."""
    folder = Path(folder)
    pointer = _read_meta(folder / POINTER)
    if pointer is not None and isinstance(pointer.get("meta"), str):
        meta_path = folder / pointer["meta"]
        meta = _read_meta(meta_path)
        if meta is not None and meta.get("state_sha256") == pointer.get("state_sha256"):
            gen = Generation(meta_path, meta)
            if gen.complete() and all(g.update <= gen.update for g in generations(folder) if g.complete()):
                return gen, "pointer"
    for gen in generations(folder):
        if gen.complete():
            return gen, "newest complete snapshot (pointer missing, torn or stale)"
    return None, "none"


@dataclass
class Resume:
    """One run's resume folder. ``identity`` is the caller's part; ``bind`` adds the data and recipe identity."""

    folder: Path
    every: int
    identity: dict
    data_identity: dict | None = None
    loaded: Generation | None = None
    found_by: str | None = None
    history: list = field(default_factory=list)

    def __post_init__(self) -> None:
        self.folder = Path(self.folder)
        if self.every < 1:
            raise cli.InputError("--save-every must be >= 1")

    @property
    def base_sha256(self) -> str:
        return _sha256_json(self.identity)

    @property
    def sha256(self) -> str:
        if self.data_identity is None:
            raise RuntimeError("Resume.bind was not called")
        return _sha256_json({"run": self.identity, "data": self.data_identity})

    def _refuse_done(self) -> None:
        if (self.folder / DONE).exists():
            raise ResumeRefused(f"{self.folder / DONE}: this run already finished; a finished run is never resumed "
                                f"(use a new resume folder for a new run)")

    def precheck(self) -> None:
        """Before anything is built: refuse a finished run, or any snapshot of another run (by the caller's
        identity). Reads only meta files; writes nothing."""
        self._refuse_done()
        for gen in generations(self.folder):
            if gen.meta.get("base_identity_sha256") != self.base_sha256:
                keys = _diff(gen.meta.get("identity", {}).get("run", {}), self.identity)
                raise ResumeRefused(f"{self.folder}: {gen.meta_path.name} is a different run (differs in {keys}); "
                                    f"it is never reused. Move the folder aside to start this run from update 0.")

    def bind(self, data_identity: dict) -> Generation | None:
        """Add the data and recipe identity and check every snapshot's meta against the full identity, before
        any snapshot is loaded or written. Returns the generation to resume from, or None for a fresh run."""
        self.data_identity = dict(data_identity)
        self.precheck()
        gens = generations(self.folder)
        for gen in gens:
            if gen.meta.get("identity_sha256") != self.sha256:
                keys = _diff(gen.meta.get("identity", {}).get("data", {}), self.data_identity)
                raise ResumeRefused(f"{self.folder}: {gen.meta_path.name} has a different data identity or recipe "
                                    f"(differs in {keys}); it is never reused. Move the folder aside to start over.")
        gen, how = newest_complete(self.folder)
        if gen is None and gens:
            print(f"[resume] {self.folder}: snapshots of this run exist but none is complete; starting at update 0",
                  flush=True)
        self.loaded, self.found_by = gen, how
        return gen

    def check_recipe(self, recipe: dict) -> None:
        """The matched recipe in force must be the bound one (checked before every save)."""
        bound = (self.data_identity or {}).get("matched_recipe")
        if bound != recipe:
            raise RuntimeError(f"the matched recipe changed during the run: {recipe} != bound {bound}; not saved")

    def load(self, gen: Generation) -> dict:
        """Read the state once, verify those exact bytes, then deserialize them on the CPU."""
        data = gen.state_path.read_bytes()
        if hashlib.sha256(data).hexdigest() != gen.meta.get("state_sha256"):
            raise ResumeRefused(f"{gen.state_path}: changed since it was checked; move the folder aside")
        state = load_state_bytes(data)
        if state.get("identity_sha256") != self.sha256 or state.get("update") != gen.update:
            raise ResumeRefused(f"{gen.state_path}: its identity or update does not match its meta; move the folder aside")
        self.history = list(state.get("history", [])) + [{"from_update": gen.update, "at": _now(),
                                                         "found_by": self.found_by}]
        return state

    def due(self, done: int, total: int) -> bool:
        """Save after every ``every`` updates and after the last (a crash while scoring then re-scores only)."""
        return done % self.every == 0 or done == total

    def save(self, state: dict) -> None:
        import torch

        self.folder.mkdir(parents=True, exist_ok=True)
        state = {**state, "format": FORMAT, "identity_sha256": self.sha256, "history": self.history}
        buf = io.BytesIO()
        torch.save(state, buf)
        data = buf.getvalue()
        sha = hashlib.sha256(data).hexdigest()
        stem = f"snap-{state['update']:06d}-{sha}"
        meta = {"format": FORMAT, "update": state["update"], "updates": state["updates"], "state_sha256": sha,
                "saved_at": _now(), "identity": {"run": self.identity, "data": self.data_identity},
                "base_identity_sha256": self.base_sha256, "identity_sha256": self.sha256}
        meta_bytes = (json.dumps(meta, indent=1, sort_keys=True, default=str) + "\n").encode()
        _write_atomic(self.folder / f"{stem}.json", meta_bytes)  # meta first: any state file has a readable identity
        _write_atomic(self.folder / f"{stem}.pt", data)
        _write_atomic(self.folder / POINTER, (json.dumps({"format": FORMAT, "meta": f"{stem}.json", "state_sha256": sha,
                                                          "update": state["update"]}, indent=1) + "\n").encode())
        complete = [g for g in generations(self.folder) if g.complete()]
        for old in complete[KEEP:]:
            old.state_path.unlink(missing_ok=True)
            old.meta_path.unlink(missing_ok=True)

    def record(self) -> dict:
        """What ``run.json`` says about resuming (not part of the recipe or the config hash)."""
        return {"dir": str(self.folder), "save_every": self.every, "identity_sha256": self.sha256,
                "resumed": bool(self.history), "resumes": self.history,
                "resumed_from_update": self.history[-1]["from_update"] if self.history else None,
                "equivalence": "same recipe resumed (bit-identical to an uninterrupted run on CPU only)"}


# --- completion: DONE.json, written last ------------------------------------------------------------------------------

def finish(resume_dir: Path, results: Path, checkpoints: Path) -> dict:
    """Plain words: write ``DONE.json`` once the final outputs at ``results``/``checkpoints`` (the verified
    copy off the VM) are this run's finished outputs; refuse otherwise."""
    resume_dir, results, checkpoints = Path(resume_dir), Path(results), Path(checkpoints)
    if (resume_dir / DONE).exists():
        raise ResumeRefused(f"{resume_dir / DONE} already exists")
    run_path, weights = results / "run.json", checkpoints / "model.pt"
    for p in (run_path, weights):
        if not p.is_file():
            raise ResumeRefused(f"missing {p}: copy the final outputs first")
    run = json.loads(run_path.read_text(encoding="utf-8"))
    rec = run.get("resume") or {}
    gen, _ = newest_complete(resume_dir)
    if gen is None:
        raise ResumeRefused(f"{resume_dir}: no complete snapshot")
    if rec.get("identity_sha256") != gen.meta.get("identity_sha256"):
        raise ResumeRefused(f"{run_path}: resume identity {rec.get('identity_sha256')} is not the snapshots' "
                            f"{gen.meta.get('identity_sha256')}")
    if gen.update != gen.meta.get("updates"):
        raise ResumeRefused(f"{resume_dir}: the newest snapshot is update {gen.update} of {gen.meta.get('updates')}")
    weights_sha = _sha256_file(weights)
    if weights_sha != run.get("checkpoint_sha256"):
        raise ResumeRefused(f"{weights}: sha256 {weights_sha} is not run.json's checkpoint_sha256")
    done = {"format": FORMAT, "identity_sha256": gen.meta["identity_sha256"], "results": str(results),
            "checkpoints": str(checkpoints), "run_json_sha256": _sha256_file(run_path), "weights_sha256": weights_sha,
            "final_snapshot": gen.meta_path.name, "finished_at": _now()}
    _write_atomic(resume_dir / DONE, (json.dumps(done, indent=1, sort_keys=True) + "\n").encode())
    return done


def main(argv: list[str] | None = None) -> int:
    def body() -> None:
        p = cli.parser("python -m promptshield.train.resume finish",
                       "Mark a resumable run finished, after its final outputs were copied and verified.")
        p.add_argument("command", choices=["finish"])
        p.add_argument("--resume-dir", type=Path, required=True)
        p.add_argument("--results", type=Path, required=True, help="the copied results folder (run.json)")
        p.add_argument("--checkpoints", type=Path, required=True, help="the copied checkpoints folder (model.pt)")
        args = p.parse_args(argv)
        done = finish(args.resume_dir, args.results, args.checkpoints)
        print(f"wrote {args.resume_dir / DONE} (weights {done['weights_sha256'][:12]})")

    return cli.run(body)


if __name__ == "__main__":
    sys.exit(main())
