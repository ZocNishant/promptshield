"""Install mamba-ssm for MambaVision-T into the project venv on Colab (spec 4a; DECISIONS 2026-12-05).

    uv run --no-sync python -m promptshield.spike.mamba_install --log /content/mamba_install.log \\
        --drive /content/drive/MyDrive/promptshield [--work /content/mamba-build]

Run it with the venv's interpreter (``uv run --no-sync``): everything is installed into the
interpreter running this module, never the system Python. Pins: ``configs/step4/mamba_build.json``.

First, this VM's GPU must be a supported one (``promptshield.gpu``: G4 sm_120, A100 sm_80, H100
sm_90, L4 sm_89); its arch picks the wheel. Wheels are keyed by GPU arch (DECISIONS 2026-12-05, any supported
Colab GPU): each is built for its own arch only, on that GPU. Two modes, chosen by the config's
``wheels[<arch>]`` entry:

- **build** (``null``): download the pinned sdist and check its SHA-256; unpack it; check the repo's
  patch file's SHA-256 and apply it with ``patch -p1``; check the patched ``setup.py``'s SHA-256;
  check that nvcc's CUDA major version equals torch's; build one wheel for this arch only
  (``PROMPTSHIELD_MAMBA_ARCH``, read by the patch) with this interpreter (no build isolation,
  ``MAMBA_FORCE_BUILD=TRUE``), timed.
- **drive** (``{file, sha256, torch, cuda, python, gpu}``): take the wheel from
  ``<drive>/<drive_wheel_dir>/<arch>/``, check its SHA-256 and that this torch, CUDA and Python are
  the ones it was built for.

Both then install the wheel with every package already in the venv pinned to its installed version
(a constraints file from ``uv pip freeze``), so torch and the locked environment can't change; any
change is a failure. causal-conv1d is not installed: MambaVision doesn't use it, and mamba-ssm
imports it optionally. Then the kernel check (``promptshield.spike.mamba_check``) runs in a fresh
process, on this session's GPU, in both modes: every session checks the kernels it uses. **Only in
build mode, and only if the check passes,** the wheel is copied to ``<drive>/<drive_wheel_dir>/<arch>/``
(refused if a file of that name is there) and re-hashed there; its ``wheels`` entry for the config is
printed and written beside it as ``<wheel>.json``.

Log lines read by ``promptshield.spike.run``: ``GPU_ARCH <arch> <name>`` (the GPU the check ran on),
``EXIT <n>`` (0 = installed into the venv) and ``KERNEL_CHECK ...`` (only ``ok`` lets
``mambavision_t`` run, and only on a GPU of that arch). Exit code: 0 when installed and the check
passed, 1 when not, 2 for refused input (a bad config, an existing log, an unsupported GPU), with
nothing done.
"""

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import IO

from promptshield import gpu as gpus
from promptshield.spike.configs import SpikeInputError

REPO = Path(__file__).resolve().parents[3]
BUILD_CONFIG = REPO / "configs/step4/mamba_build.json"
_KEYS = ("package", "version", "sdist_url", "sdist_sha256", "patch", "patch_sha256", "patched_setup_py_sha256",
         "archs", "drive_wheel_dir", "wheels")
_WHEEL_KEYS = ("file", "sha256", "torch", "cuda", "python", "gpu")
_HEX64 = re.compile(r"[0-9a-f]{64}")


class StepFailure(RuntimeError):
    """A build or install step failed; the message goes to the log."""


def _python() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_build_config(path: Path = BUILD_CONFIG) -> dict:
    """The pins, checked; SpikeInputError on any problem."""
    try:
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SpikeInputError(f"{path}: unreadable: {exc}") from None
    if not isinstance(cfg, dict) or set(cfg) != set(_KEYS):
        raise SpikeInputError(f"{path}: keys must be exactly {sorted(_KEYS)}")
    for key in ("sdist_sha256", "patch_sha256", "patched_setup_py_sha256"):
        if not isinstance(cfg[key], str) or not _HEX64.fullmatch(cfg[key]):
            raise SpikeInputError(f"{path}: {key} must be 64 lowercase hex characters")
    if cfg["archs"] != list(gpus.ARCHS):
        raise SpikeInputError(f"{path}: archs must be {list(gpus.ARCHS)}, the supported GPUs")
    wheels = cfg["wheels"]
    if not isinstance(wheels, dict) or set(wheels) != set(gpus.ARCHS):
        raise SpikeInputError(f"{path}: wheels must have exactly one entry per arch {list(gpus.ARCHS)}")
    for arch, wheel in wheels.items():
        if wheel is None:
            continue
        if not isinstance(wheel, dict) or set(wheel) != set(_WHEEL_KEYS):
            raise SpikeInputError(f"{path}: wheels.{arch} must be null or have exactly {sorted(_WHEEL_KEYS)}")
        if not isinstance(wheel["sha256"], str) or not _HEX64.fullmatch(wheel["sha256"]):
            raise SpikeInputError(f"{path}: wheels.{arch}.sha256 must be 64 lowercase hex characters")
        if Path(wheel["file"]).name != wheel["file"] or not wheel["file"].endswith(".whl"):
            raise SpikeInputError(f"{path}: wheels.{arch}.file must be a bare .whl file name")
    return cfg


def nvcc_cuda_version(nvcc_output: str) -> str:
    """'13.0' from ``nvcc --version`` output ("Cuda compilation tools, release 13.0, V13.0.88")."""
    m = re.search(r"release (\d+)\.(\d+)", nvcc_output)
    if not m:
        raise StepFailure(f"can't read the CUDA version from nvcc: {nvcc_output.strip()[-200:]!r}")
    return f"{m.group(1)}.{m.group(2)}"


def constraints_from_freeze(freeze: str) -> list[str]:
    """``name==version`` lines of ``uv pip freeze`` (editable and URL installs left out)."""
    return sorted(line.strip() for line in freeze.splitlines() if "==" in line and not line.startswith("-e"))


def changed_packages(before: list[str], after: list[str]) -> list[str]:
    """Pins in ``before`` that are no longer installed as pinned (a changed or removed package)."""
    now = set(after)
    return [pin for pin in before if pin not in now]


def save_wheel(wheel: Path, dest_dir: Path, entry: dict) -> Path:
    """Copy the wheel into ``dest_dir`` without replacing anything, re-hash the copy, and write
    the config entry beside it. Refuses (FileExistsError) if either file is already there."""
    dest, meta = dest_dir / wheel.name, dest_dir / f"{wheel.name}.json"
    if dest.exists() or meta.exists() or dest.is_symlink():
        raise FileExistsError(f"{dest} (or its .json) already exists; nothing is overwritten")
    dest_dir.mkdir(parents=True, exist_ok=True)
    partial = dest_dir / f".{wheel.name}.partial"
    shutil.copyfile(wheel, partial)
    if sha256(partial) != entry["sha256"]:
        partial.unlink()
        raise StepFailure("the copy on Drive doesn't match the built wheel's SHA-256")
    os.rename(partial, dest)  # single writer per Drive folder (DECISIONS 2026-12-04, issue #30)
    meta.write_text(json.dumps(entry, indent=2) + "\n", encoding="utf-8")
    return dest


class _Log:
    def __init__(self, f: IO[str]):
        self.f = f

    def line(self, text: str) -> None:
        print(text, file=self.f, flush=True)
        print(text, flush=True)

    def run(self, cmd: list[str], *, cwd: Path | None = None, env: dict | None = None, quiet: bool = False) -> str:
        """Run ``cmd``, appending its output to the log; StepFailure on a non-zero exit."""
        self.line(f"$ {' '.join(cmd)}")
        proc = subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              check=False)
        self.f.write(proc.stdout)
        self.f.flush()
        if not quiet:
            print(proc.stdout[-3000:], flush=True)
        if proc.returncode != 0:
            raise StepFailure(f"exit {proc.returncode}: {' '.join(cmd)}")
        return proc.stdout


def _freeze(log: _Log, uv: str) -> list[str]:
    return constraints_from_freeze(log.run([uv, "pip", "freeze", "--python", sys.executable, "--exclude-editable"],
                                           quiet=True))


def _build(cfg: dict, log: _Log, work: Path, uv: str, cons: Path, arch: str) -> Path:
    import torch

    sdist = work / Path(cfg["sdist_url"]).name
    log.line(f"downloading {cfg['sdist_url']}")
    urllib.request.urlretrieve(cfg["sdist_url"], sdist)  # pinned https URL, hash-checked below
    if (got := sha256(sdist)) != cfg["sdist_sha256"]:
        raise StepFailure(f"sdist SHA-256 {got} != pinned {cfg['sdist_sha256']}")
    log.line(f"sdist SHA-256 ok: {got}")
    patch = REPO / cfg["patch"]
    if (got := sha256(patch)) != cfg["patch_sha256"]:
        raise StepFailure(f"patch {patch} SHA-256 {got} != pinned {cfg['patch_sha256']}")
    with tarfile.open(sdist) as tar:
        tar.extractall(work, filter="data")
    src = work / f"{cfg['package'].replace('-', '_')}-{cfg['version']}"
    log.run(["patch", "-p1", "--forward", "--no-backup-if-mismatch", "-i", str(patch)], cwd=src)
    if (got := sha256(src / "setup.py")) != cfg["patched_setup_py_sha256"]:
        raise StepFailure(f"patched setup.py SHA-256 {got} != pinned {cfg['patched_setup_py_sha256']}")
    log.line("patch applied; patched setup.py SHA-256 ok")
    cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    nvcc = nvcc_cuda_version(log.run([f"{cuda_home}/bin/nvcc", "--version"]))
    if nvcc.split(".")[0] != str(torch.version.cuda).split(".")[0]:
        raise StepFailure(f"nvcc is CUDA {nvcc} but torch was built with CUDA {torch.version.cuda}: "
                          "the major versions must match")
    log.line(f"nvcc CUDA {nvcc}, torch CUDA {torch.version.cuda}, torch {torch.__version__}")
    log.run([uv, "pip", "install", "--python", sys.executable, "--constraint", str(cons),
             "setuptools", "packaging", "ninja", "wheel"])
    out = work / "dist"
    out.mkdir()
    env = {**os.environ, "MAMBA_FORCE_BUILD": "TRUE", "CUDA_HOME": cuda_home,
           "PROMPTSHIELD_MAMBA_ARCH": arch.removeprefix("sm_")}
    log.line(f"building for {arch} only")
    t0 = time.monotonic()
    try:
        log.run([sys.executable, "-c", f"from setuptools import build_meta; build_meta.build_wheel({str(out)!r})"],
                cwd=src, env=env, quiet=True)
    finally:
        log.line(f"BUILD_SECONDS {time.monotonic() - t0:.0f}")
    wheels = sorted(out.glob("*.whl"))
    if len(wheels) != 1:
        raise StepFailure(f"expected one wheel in {out}, found {[w.name for w in wheels]}")
    return wheels[0]


def _from_drive(cfg: dict, drive: Path, arch: str) -> Path:
    import torch

    w = cfg["wheels"][arch]
    path = drive / cfg["drive_wheel_dir"] / arch / w["file"]
    if not path.is_file():
        raise StepFailure(f"{path} not found on Drive")
    if (got := sha256(path)) != w["sha256"]:
        raise StepFailure(f"{path} SHA-256 {got} != pinned {w['sha256']}")
    here = {"torch": torch.__version__, "cuda": str(torch.version.cuda), "python": _python()}
    wanted = {k: w[k] for k in here}
    if here != wanted:
        raise StepFailure(f"the wheel was built for {wanted}; this environment is {here}")
    return path


def install(cfg: dict, log: _Log, drive: Path, work: Path, arch: str) -> tuple[Path, str]:
    """Build or fetch this arch's wheel and install it into this venv; returns (wheel, mode)."""
    uv = shutil.which("uv")
    if uv is None:
        raise StepFailure("uv not found on PATH")
    log.line(f"python {sys.executable} ({platform.python_version()})")
    before = _freeze(log, uv)
    cons = work / "constraints.txt"
    cons.write_text("\n".join(before) + "\n", encoding="utf-8")
    log.line(f"constraints: {len(before)} installed packages pinned")
    mode = "drive" if cfg["wheels"][arch] is not None else "build"
    wheel = _from_drive(cfg, drive, arch) if mode == "drive" else _build(cfg, log, work, uv, cons, arch)
    log.line(f"wheel ({mode}): {wheel.name} SHA-256 {sha256(wheel)}")
    log.run([uv, "pip", "install", "--python", sys.executable, "--constraint", str(cons), str(wheel)])
    after = _freeze(log, uv)
    if changed := changed_packages(before, after):
        raise StepFailure(f"installing mamba-ssm changed locked packages: {changed}")
    log.line(f"added packages: {sorted(set(after) - set(before))}")
    return wheel, mode


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--drive", type=Path, required=True, help="the MyDrive/promptshield folder")
    ap.add_argument("--work", type=Path, default=Path("/content/mamba-build"))
    ap.add_argument("--build-config", type=Path, default=BUILD_CONFIG)
    args = ap.parse_args(argv)
    try:
        cfg = load_build_config(args.build_config)
        if args.log.exists():
            raise SpikeInputError(f"{args.log} already exists; nothing is overwritten")
        if args.work.exists():
            raise SpikeInputError(f"{args.work} already exists; use a fresh work folder")
        here = gpus.current()
    except (SpikeInputError, gpus.UnsupportedGPU) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    args.work.mkdir(parents=True)
    with open(args.log, "x", encoding="utf-8") as f:
        log = _Log(f)
        log.line(f"mamba-ssm {cfg['version']} for MambaVision-T; pins {args.build_config.name}")
        log.line(f"GPU_ARCH {here['arch']} {here['gpu']}")
        try:
            wheel, mode = install(cfg, log, args.drive, args.work, here["arch"])
            log.line("EXIT 0")
        except Exception as exc:  # noqa: BLE001 - a failed install is a result, recorded in the log
            log.line(f"install failed: {type(exc).__name__}: {exc}")
            log.line("EXIT 1")
            log.line("KERNEL_CHECK failed: not run, because the install failed")
            return 1
        check = subprocess.run([sys.executable, "-m", "promptshield.spike.mamba_check"], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, check=False)
        for line in check.stdout.splitlines():
            log.line(line)
        ok = check.returncode == 0 and "KERNEL_CHECK ok" in check.stdout.splitlines()
        if not ok:
            log.line("WHEEL_NOT_SAVED: the kernel check did not pass")
            return 1
        if mode == "build":
            import torch

            entry = {"file": wheel.name, "sha256": sha256(wheel), "torch": torch.__version__,
                     "cuda": str(torch.version.cuda), "python": _python(), "gpu": here["gpu"]}
            try:
                dest = save_wheel(wheel, args.drive / cfg["drive_wheel_dir"] / here["arch"], entry)
            except (OSError, StepFailure) as exc:
                log.line(f"WHEEL_NOT_SAVED: {type(exc).__name__}: {exc}")
                return 0
            log.line(f"WHEEL_SAVED {dest}")
            log.line(f'WHEEL_CONFIG_ENTRY "wheels"."{here["arch"]}": {json.dumps(entry)}')
    return 0


if __name__ == "__main__":
    sys.exit(main())
