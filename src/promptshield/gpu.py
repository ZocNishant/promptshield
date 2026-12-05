"""Which Colab GPUs Step 4 and 5 run on (DECISIONS 2026-12-05, any supported Colab GPU).

    uv run --no-sync python -m promptshield.gpu [cuda:N]

Plain words: four GPU types are supported, told apart by their CUDA compute capability:

| Colab | GPU | capability | arch |
| --- | --- | --- | --- |
| G4 | NVIDIA RTX PRO 6000 Blackwell | 12.0 | sm_120 |
| A100 | NVIDIA A100 | 8.0 | sm_80 |
| H100 | NVIDIA H100 | 9.0 | sm_90 |
| L4 | NVIDIA L4 | 8.9 | sm_89 |

Anything else is refused with a reason: no CUDA GPU (a TPU or CPU runtime), a GPU without native
bf16 (compute capability below 8.0, such as the T4), or another CUDA GPU this project hasn't
supported. The command prints the supported GPU's record as JSON (exit 0) or the reason (exit 2).
"""

import json
import re
import sys

SUPPORTED = {(12, 0): "G4", (8, 0): "A100", (9, 0): "H100", (8, 9): "L4"}
ARCHS = tuple(f"sm_{major}{minor}" for major, minor in SUPPORTED)
_USE = "use a Colab G4 (RTX PRO 6000), A100, H100 or L4"
CUDA_FORM = re.compile(r"cuda(?::(0|[1-9][0-9]*))?")  # "cuda" or "cuda:N", nothing else
TEST_DEVICES = ("cpu", "mps")  # the non-CUDA devices allowed, for tests on the Mac


class UnsupportedGPU(RuntimeError):
    """Not a GPU this project runs on; the message says why."""


def classify(name: str, capability: tuple[int, int]) -> dict:
    """The record for a supported GPU; UnsupportedGPU with the reason for any other."""
    major, minor = capability
    arch = f"sm_{major}{minor}"
    if capability < (8, 0):
        raise UnsupportedGPU(f"{name} ({arch}) has no native bf16, which training needs: {_USE} "
                             "(the T4 is not supported)")
    if capability not in SUPPORTED:
        raise UnsupportedGPU(f"{name} ({arch}) is not a supported GPU: {_USE}")
    return {"gpu": name, "colab": SUPPORTED[capability], "arch": arch, "capability": f"{major}.{minor}"}


def resolve(device: str = "cuda") -> dict:
    """Resolve ``device`` ("cuda" or "cuda:N") to one CUDA device, check *that* device, and make it
    torch's current device, so every later default-device call (allocation, synchronize, memory
    counters, names) refers to it. Returns its record with ``index`` and ``device`` ("cuda:N").
    UnsupportedGPU if it isn't CUDA, doesn't exist or isn't a supported GPU."""
    if not isinstance(device, str) or not (m := CUDA_FORM.fullmatch(device)):
        raise UnsupportedGPU(f"{device!r} is not a CUDA device ('cuda' or 'cuda:N'): {_USE}")
    import torch

    if not torch.cuda.is_available():
        raise UnsupportedGPU(f"no CUDA GPU (a TPU or CPU runtime is not CUDA): {_USE}")
    index = int(m.group(1)) if m.group(1) is not None else torch.cuda.current_device()
    if not 0 <= index < torch.cuda.device_count():
        raise UnsupportedGPU(f"there is no CUDA device {index} (this VM has {torch.cuda.device_count()})")
    rec = classify(torch.cuda.get_device_name(index), tuple(torch.cuda.get_device_capability(index)))
    props = torch.cuda.get_device_properties(index)
    torch.cuda.set_device(index)
    uuid = getattr(props, "uuid", None)
    return {**rec, "index": index, "device": f"cuda:{index}", "uuid": str(uuid) if uuid is not None else None,
            "memory_bytes": props.total_memory}


def current() -> dict:
    """torch's current CUDA device, checked (``resolve("cuda")``)."""
    return resolve("cuda")


def describe(device: str) -> dict:
    """The record for ``device``, from an explicit allow-list (Codex re-check P2): ``resolve`` for the
    CUDA forms ("cuda", "cuda:N"), ``{"device": "cpu", "gpu": "cpu"}`` for "cpu" or "mps" (tests).
    Anything else, an unknown accelerator ("xpu:0") or a malformed CUDA string ("cuda:x", "cuda:-1",
    " cuda"), is UnsupportedGPU, never a raw torch error."""
    if isinstance(device, str) and device in TEST_DEVICES:
        return {"device": device, "gpu": device}
    if isinstance(device, str) and device.startswith("cuda"):
        return resolve(device)
    raise UnsupportedGPU(f"{device!r} is not an allowed device (cuda, cuda:N, or cpu/mps for tests): {_USE}")


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    try:
        rec = resolve(args[0] if args else "cuda")
    except UnsupportedGPU as exc:
        print(f"error: unsupported runtime: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(rec))
    return 0


if __name__ == "__main__":
    sys.exit(main())
