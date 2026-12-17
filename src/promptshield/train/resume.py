"""Resumable training: a checkpoint of the whole training state every N updates, bound to the run's identity.

Plain words. A run that is cut off (a Colab disconnect) restarts from its last saved update and ends
with the same weights it would have had without the cut, because everything the next update depends
on is saved and restored:

- the model weights and the AdamW state (moments and step counts);
- the learning-rate schedule's state: the base learning rates and the update count (the warmup+cosine
  factor is a pure function of the update number, ``train.run.lr_factor``);
- the torch CPU RNG state and, on CUDA, the device's RNG state, taken after the update;
- the data-order position: the next update index into the seeded schedule (``train.data.schedule``;
  augmentation is seeded per (seed, epoch, pair), so restarting the loader at that update gives the
  same batches);
- the micro-batch chosen on the first update (never probed again on resume), the losses and the
  train-log rows so far, and the elapsed training time.

**Identity.** Every state carries the SHA-256 of the run's identity: what decides the result (arm,
config, seed, recipe, teacher digest, dataset and split file, spec, git commit and dirty flag, GPU model
and software versions) plus the data identity computed in ``train.run.train`` (schedule SHA-256, the
number of train pairs, the SHA-256 of the image targets). A state is used only if both match exactly;
any difference is refused (exit 2), listing the keys that differ, never silently reused. A finished
run (``DONE.json``) is refused too.

**On disk** (``--resume-dir``, on Drive in the notebook): ``state-<update>.pt`` and ``state.json``,
the pointer naming the current state file and its SHA-256. A new state is written to a temporary
name and renamed, then the pointer is replaced, then the previous state file is deleted; a crash at
any point leaves a pointer to a complete state. ``torch.load(weights_only=True)``: no pickled code.
"""

import hashlib
import json
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from promptshield.eval import cli

FORMAT = "promptshield-train-resume/1"
POINTER = "state.json"
DONE = "DONE.json"
# environment keys that decide the numbers; the GPU's uuid and the CPU count change between Colab
# sessions on the same hardware and do not
ENV_KEYS = ("gpu", "device", "gpu_arch", "gpu_capability", "gpu_memory_bytes", "cuda", "cudnn", "python",
            "torch", "torchvision", "timm")


class ResumeRefused(cli.InputError):
    """A saved state that does not belong to this run, a finished run, or a damaged resume folder. Exit 2."""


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


def env_identity(environment: dict) -> dict:
    return {k: environment.get(k) for k in ENV_KEYS}


def _diff(saved: dict, now: dict) -> list[str]:
    return sorted(k for k in set(saved) | set(now) if saved.get(k) != now.get(k))


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


@dataclass
class Resume:
    """One run's resume folder. ``identity`` is the caller's part; ``bind`` adds the data identity."""

    folder: Path
    every: int
    identity: dict
    data_identity: dict | None = None
    loaded: dict | None = None  # the pointer of the state resumed from, if any
    history: list = field(default_factory=list)

    def __post_init__(self) -> None:
        self.folder = Path(self.folder)
        if self.every < 1:
            raise cli.InputError("--save-every must be >= 1")

    # --- identity ---------------------------------------------------------------------------------------------------

    @property
    def base_sha256(self) -> str:
        return _sha256_json(self.identity)

    @property
    def sha256(self) -> str:
        if self.data_identity is None:
            raise RuntimeError("Resume.bind was not called")
        return _sha256_json({"run": self.identity, "data": self.data_identity})

    def _pointer(self) -> dict | None:
        path = self.folder / POINTER
        if not path.is_file():
            return None
        try:
            pointer = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ResumeRefused(f"{path}: unreadable resume pointer ({exc}); move the folder aside to start over") from None
        if not isinstance(pointer, dict) or pointer.get("format") != FORMAT:
            raise ResumeRefused(f"{path}: not a {FORMAT} pointer; move the folder aside to start over")
        return pointer

    def precheck(self) -> dict | None:
        """Before anything is built: refuse a finished run or a saved state of another run (by the
        caller's identity; the data identity is checked again in ``bind``). Returns the pointer or None."""
        if (self.folder / DONE).exists():
            raise ResumeRefused(f"{self.folder / DONE}: this run already finished; a finished run is never resumed "
                                f"(use a new resume folder for a new run)")
        pointer = self._pointer()
        if pointer is None:
            if self.folder.is_dir() and any(p.name.startswith("state-") for p in self.folder.iterdir()):
                raise ResumeRefused(f"{self.folder}: state files without a {POINTER} pointer; move the folder aside")
            return None
        if pointer.get("base_identity_sha256") != self.base_sha256:
            keys = _diff(pointer.get("identity", {}).get("run", {}), self.identity)
            raise ResumeRefused(f"{self.folder}: the saved partial run is a different run (differs in {keys}); "
                                f"it is never reused. Move the folder aside to start this run from update 0.")
        return pointer

    def bind(self, data_identity: dict) -> Path | None:
        """Add the data identity (schedule, pairs, targets) and check it against a saved state. Returns the
        path of the state file to resume from (read it with ``load``), or None for a fresh run."""
        self.data_identity = dict(data_identity)
        pointer = self.precheck()
        if pointer is None:
            return None
        if pointer.get("identity_sha256") != self.sha256:
            keys = _diff(pointer.get("identity", {}).get("data", {}), self.data_identity)
            raise ResumeRefused(f"{self.folder}: the saved partial run trained on different data (differs in {keys}); "
                                f"it is never reused. Move the folder aside to start this run from update 0.")
        state_path = self.folder / str(pointer.get("state"))
        if not state_path.is_file() or _sha256_file(state_path) != pointer.get("state_sha256"):
            raise ResumeRefused(f"{state_path}: missing or not the file the pointer names (sha256); move the folder aside")
        self.loaded = pointer
        return state_path

    def load(self, state_path: Path, device: str) -> dict:
        import torch

        state = torch.load(state_path, map_location=device, weights_only=True)
        if state.get("identity_sha256") != self.sha256 or state.get("update") != self.loaded["update"]:
            raise ResumeRefused(f"{state_path}: its identity or update does not match the pointer; move the folder aside")
        self.history = list(state.get("history", [])) + [{"from_update": state["update"], "at": _now()}]
        return state

    # --- saving -----------------------------------------------------------------------------------------------------

    def due(self, done: int, total: int) -> bool:
        """Save after every ``every`` updates and after the last (so a crash while scoring resumes with no
        updates left)."""
        return done % self.every == 0 or done == total

    def save(self, state: dict) -> None:
        import io

        import torch

        self.folder.mkdir(parents=True, exist_ok=True)
        old = self._pointer()
        state = {**state, "format": FORMAT, "identity_sha256": self.sha256, "history": self.history}
        buf = io.BytesIO()
        torch.save(state, buf)
        data = buf.getvalue()
        name = f"state-{state['update']:06d}.pt"
        _write_atomic(self.folder / name, data)
        pointer = {"format": FORMAT, "state": name, "state_sha256": hashlib.sha256(data).hexdigest(),
                   "update": state["update"], "updates": state["updates"], "saved_at": _now(),
                   "identity": {"run": self.identity, "data": self.data_identity},
                   "base_identity_sha256": self.base_sha256, "identity_sha256": self.sha256}
        _write_atomic(self.folder / POINTER, (json.dumps(pointer, indent=1, sort_keys=True, default=str) + "\n").encode())
        if old and old.get("state") != name:
            (self.folder / str(old["state"])).unlink(missing_ok=True)

    def record(self) -> dict:
        """What ``run.json`` says about resuming (not part of the recipe or the config hash)."""
        return {"dir": str(self.folder), "save_every": self.every, "identity_sha256": self.sha256,
                "resumed": bool(self.history), "resumes": self.history,
                "resumed_from_update": self.history[-1]["from_update"] if self.history else None}

    def mark_done(self, info: dict) -> None:
        _write_atomic(self.folder / DONE, (json.dumps({**info, "identity_sha256": self.sha256, "finished_at": _now()},
                                                      indent=1, sort_keys=True) + "\n").encode())
