"""Install mamba-ssm for MambaVision-T into the project venv on Colab (spec 4a; DECISIONS 2026-12-05).

    uv run --no-sync python -m promptshield.spike.mamba_install --session results/step-4/sessions/<id> \\
        --drive /content/drive/MyDrive/promptshield [--work /content/mamba-build-<id>]

Run it with the venv's interpreter (``uv run --no-sync``): everything is installed into the
interpreter running this module, never the system Python. Pins: ``configs/step4/mamba_build.json``.

It belongs to one session (``promptshield.spike.session``): it refuses a session started on another
VM, and uses the session's resolved CUDA device (``promptshield.gpu.resolve``: G4 sm_120, A100 sm_80,
H100 sm_90, L4 sm_89), whose arch picks the wheel. Wheels are keyed by GPU arch (DECISIONS
2026-12-05, any supported Colab GPU): each is built for its own arch only. Two modes, chosen by the
config's ``wheels[<arch>]`` entry:

- **build** (``null``): download the pinned sdist and check its SHA-256; unpack it; check the repo's
  patch file's SHA-256 and apply it with ``patch -p1``; check the patched ``setup.py``'s SHA-256;
  check that nvcc's CUDA major version equals torch's; build one wheel for this arch only
  (``PROMPTSHIELD_MAMBA_ARCH``, read by the patch) with this interpreter (no build isolation,
  ``MAMBA_FORCE_BUILD=TRUE``), timed.
- **drive** (``{file, sha256, torch, cuda, python, gpu}``): take the wheel from
  ``<drive>/<drive_wheel_dir>/<arch>/``, check its SHA-256 and that this torch, CUDA and Python are
  the ones it was built for.

In both modes, **before installing**, the wheel's compiled CUDA targets are read with ``cuobjdump``
from its ``selective_scan_cuda`` extension (ELF and PTX in separate calls, suffixes kept) and must be
exactly this arch's cubins, with no PTX (Codex P2: a digest alone
doesn't prove the target, and cubins of a nearby capability can run). The wheel is installed with
``--reinstall-package mamba-ssm`` (an already-installed same-version extension is replaced) and with
every other package in the venv pinned to its installed version (constraints from ``uv pip freeze``),
so torch and the locked environment can't change. The installed extension's SHA-256 must then equal
the one in the wheel. causal-conv1d is not installed (MambaVision doesn't use it).

Then the kernel check (``promptshield.spike.mamba_check``) runs in a fresh process on the session's
device, and must be complete (all 64 comparisons) and pass. **Only in build mode, and only if the
check passes** (on this device, every distinct comparison case once), the wheel is copied to ``<drive>/<drive_wheel_dir>/<arch>/`` (refused if a file of
that name is there), re-hashed there, and its config entry printed and written beside it.

Outputs, in the session folder: ``mamba_install.log`` (everything) and ``mamba_install.json``, the
record ``promptshield.spike.run`` requires for ``mambavision_t``: the session id and boot id, the
device, the wheel and its targets, the installed extension's SHA-256, the install's exit code and the
check's result and comparison count. Exit code: 0 when installed and the check passed, 1 when not
(a recorded result), 2 for refused input (a bad config, an existing log or record, another VM, an
unsupported GPU), with nothing done.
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
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import IO

from promptshield import gpu as gpus
from promptshield.spike import session as sessions
from promptshield.spike.configs import SpikeInputError

REPO = Path(__file__).resolve().parents[3]
BUILD_CONFIG = REPO / "configs/step4/mamba_build.json"
_KEYS = ("package", "version", "sdist_url", "sdist_sha256", "patch", "patch_sha256", "patched_setup_py_sha256",
         "archs", "drive_wheel_dir", "wheels")
_WHEEL_KEYS = ("file", "sha256", "torch", "cuda", "python", "gpu")
_HEX64 = re.compile(r"[0-9a-f]{64}")


class StepFailure(RuntimeError):
    """A build or install step failed; the message goes to the log."""


LOG_FILE = "mamba_install.log"
RECORD_FILE = "mamba_install.json"
_EXT = re.compile(r"^selective_scan_cuda[^/]*\.so$")


def extension_in_wheel(wheel: Path) -> tuple[str, bytes]:
    """The wheel's ``selective_scan_cuda*.so`` (top level): its name and bytes."""
    with zipfile.ZipFile(wheel) as z:
        names = [n for n in z.namelist() if _EXT.match(n)]
        if len(names) != 1:
            raise StepFailure(f"{wheel.name}: expected one selective_scan_cuda extension, found {names}")
        return names[0], z.read(names[0])


def installed_extension() -> tuple[Path, str]:
    """The installed mamba-ssm's ``selective_scan_cuda*.so`` in this interpreter, and its SHA-256."""
    import importlib
    import importlib.metadata

    importlib.invalidate_caches()
    try:
        dist = importlib.metadata.distribution("mamba_ssm")
    except importlib.metadata.PackageNotFoundError:
        raise StepFailure("mamba-ssm is not installed in this interpreter") from None
    found = [Path(dist.locate_file(f)) for f in (dist.files or []) if _EXT.match(str(f))]
    if len(found) != 1:
        raise StepFailure(f"expected one installed selective_scan_cuda extension, found {found}")
    return found[0], sha256(found[0])


_LISTING = {"elf": (re.compile(r"ELF file\s+\d+:\s+(\S+)"), ".cubin"),
            "ptx": (re.compile(r"PTX file\s+\d+:\s+(\S+)"), ".ptx")}
_TARGET = re.compile(r"\.(sm_\d+[a-z]?)\.(?:cubin|ptx)")


def listed_targets(output: str, kind: str) -> set[str]:
    """The targets named in one ``cuobjdump --list-elf`` (``kind`` "elf") or ``--list-ptx`` ("ptx")
    output, suffix kept (``sm_90a``, ``sm_120f``: an arch-specific or family target is not the plain
    one). StepFailure on any non-blank line that isn't a listing of that kind with a target name."""
    pattern, ext = _LISTING[kind]
    found = set()
    for line in output.splitlines():
        if not line.strip():
            continue
        m = pattern.fullmatch(line.strip())
        t = _TARGET.search(m.group(1)) if m else None
        if t is None or not m.group(1).endswith(ext) or t.end() != len(m.group(1)):
            raise StepFailure(f"cuobjdump --list-{kind}: can't read {line.strip()!r}")
        found.add(t.group(1))
    return found


def _cuobjdump(path: Path, kind: str) -> str:
    """One listing per call (NVIDIA: each list mode ignores the others). An extension with no PTX is an
    empty PTX listing; any other failure is StepFailure."""
    tool = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin/cuobjdump"
    proc = subprocess.run([str(tool), f"--list-{kind}", str(path)], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        said = (proc.stderr + proc.stdout).strip()
        if kind == "ptx" and "does not contain" in said:
            return ""
        raise StepFailure(f"cuobjdump --list-{kind} failed on {path.name}: {said[-300:]}")
    return proc.stdout


def wheel_targets(wheel: Path, arch: str) -> list[str]:
    """The CUDA targets compiled into the wheel's extension (Codex re-check P2): ELF and PTX are listed
    in separate cuobjdump calls; the ELF targets must be exactly ``arch`` (no extra, no suffixed
    variant) and there must be no PTX (each build compiles ``code=sm_XX`` only, so PTX of any target is
    an extra). StepFailure otherwise. Returns ``[arch]``."""
    name, data = extension_in_wheel(wheel)
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp) / Path(name).name
        so.write_bytes(data)
        elf = listed_targets(_cuobjdump(so, "elf"), "elf")
        ptx = listed_targets(_cuobjdump(so, "ptx"), "ptx")
    if elf != {arch}:
        raise StepFailure(f"{wheel.name} is compiled for {sorted(elf) or 'no CUDA target'}, this GPU is {arch}")
    if ptx:
        raise StepFailure(f"{wheel.name} also carries PTX for {sorted(ptx)}; a wheel must hold only {arch} cubins")
    return sorted(elf)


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
    """Build or fetch this arch's wheel, check its compiled targets, and install it into this venv
    (replacing any installed mamba-ssm); returns (wheel, mode)."""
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
    log.line(f"WHEEL_TARGETS {' '.join(wheel_targets(wheel, arch))}")
    log.run([uv, "pip", "install", "--python", sys.executable, "--constraint", str(cons),
             "--reinstall-package", cfg["package"], str(wheel)])
    after = _freeze(log, uv)
    if changed := changed_packages(before, after):
        raise StepFailure(f"installing mamba-ssm changed locked packages: {changed}")
    log.line(f"added packages: {sorted(set(after) - set(before))}")
    path, got = installed_extension()
    want = hashlib.sha256(extension_in_wheel(wheel)[1]).hexdigest()
    if got != want:
        raise StepFailure(f"the installed {path.name} (SHA-256 {got}) is not the wheel's ({want})")
    log.line(f"EXTENSION {path.name} SHA-256 {got}")
    return wheel, mode


_DETAIL = re.compile(r"KERNEL_CHECK_DETAIL (\S+) (\S+) (\S+): .* (ok|FAIL)")


def expected_cases() -> set[tuple[str, str, str]]:
    """Every (case, dtype, tensor) the kernel check compares, once each."""
    from promptshield.spike.mamba_check import CASES, TENSORS

    return {(case[0], dtype, t) for case in CASES for dtype in ("float32", "bfloat16") for t in TENSORS}


def check_lines(output: str, dev: dict) -> dict:
    """The kernel check's result from its output (Codex re-check P3): ok only if it names the device
    ``dev`` (``KERNEL_CHECK_DEVICE <device> <gpu> <arch>``, exactly once), its detail lines are exactly
    the distinct expected (case, dtype, tensor) set, each once and passing, and it ends ``KERNEL_CHECK ok``."""
    from promptshield.spike.mamba_check import N_COMPARISONS

    lines = output.splitlines()
    details = [line for line in lines if line.startswith("KERNEL_CHECK_DETAIL ")]
    results = [line.removeprefix("KERNEL_CHECK ") for line in lines if line.startswith("KERNEL_CHECK ")]
    devices = [line for line in lines if line.startswith("KERNEL_CHECK_DEVICE ")]
    failing = [line.removeprefix("KERNEL_CHECK_DETAIL ") for line in details if not line.endswith(" ok")]
    parsed = [_DETAIL.fullmatch(line) for line in details]
    keys = [m.groups()[:3] for m in parsed if m]
    want_device = f"KERNEL_CHECK_DEVICE {dev.get('device')} {dev.get('gpu')} {dev.get('arch', '-')}"
    if results and results[-1] != "ok":
        verdict = results[-1]
    elif devices != [want_device]:
        verdict = f"failed: the check reported device {devices}, expected [{want_device!r}]"
    elif None in parsed:
        verdict = "failed: unreadable comparison lines"
    elif len(keys) != len(set(keys)):
        verdict = "failed: repeated comparison cases"
    elif set(keys) != expected_cases():
        verdict = (f"failed: incomplete, {len(set(keys) & expected_cases())} of {N_COMPARISONS} comparison cases"
                   + (f", {len(set(keys) - expected_cases())} unknown" if set(keys) - expected_cases() else ""))
    elif failing:
        verdict = f"failed: {len(failing)} comparisons failed"
    elif results[-1:] != ["ok"]:
        verdict = "failed: no result"
    else:
        verdict = "ok"
    return {"kernel_check": verdict,
            "comparisons": len(details), "expected_comparisons": N_COMPARISONS, "failing": failing,
            "lines": details}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--session", type=Path, required=True)
    ap.add_argument("--drive", type=Path, required=True, help="the MyDrive/promptshield folder")
    ap.add_argument("--work", type=Path, help="default /content/mamba-build-<session id>")
    ap.add_argument("--build-config", type=Path, default=BUILD_CONFIG)
    args = ap.parse_args(argv)
    log_path, rec_path = args.session / LOG_FILE, args.session / RECORD_FILE
    try:
        cfg = load_build_config(args.build_config)
        sess = sessions.load(args.session)
        work = args.work or Path(f"/content/mamba-build-{sess['session_id']}")
        for path in (log_path, rec_path):
            if path.exists() or path.is_symlink():
                raise SpikeInputError(f"{path} already exists; nothing is overwritten")
        if work.exists():
            raise SpikeInputError(f"{work} already exists; use a fresh work folder")
        dev = gpus.resolve(sess["device"].get("device", "cuda"))
        sessions.verify_here(sess, dev)
    except (SpikeInputError, gpus.UnsupportedGPU) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    work.mkdir(parents=True)
    record: dict = {**sessions.provenance(sess), "device": dev, "mode": None, "wheel": None, "wheel_targets": None,
                    "extension": None, "install_exit": None, "kernel_check": "failed: not run", "comparisons": 0,
                    "failing": [], "lines": [], "wheel_saved": None}
    with open(log_path, "x", encoding="utf-8") as f:
        log = _Log(f)
        log.line(f"mamba-ssm {cfg['version']} for MambaVision-T; pins {args.build_config.name}; "
                 f"session {sess['session_id']}")
        log.line(f"GPU_ARCH {dev['arch']} {dev['gpu']} ({dev['device']})")
        try:
            wheel, mode = install(cfg, log, args.drive, work, dev["arch"])
            ext_path, ext_sha = installed_extension()
            record.update(mode=mode, wheel={"file": wheel.name, "sha256": sha256(wheel)},
                          wheel_targets=[dev["arch"]], extension={"file": ext_path.name, "sha256": ext_sha},
                          install_exit=0)
            log.line("EXIT 0")
        except Exception as exc:  # noqa: BLE001 - a failed install is a result, recorded in the log
            log.line(f"install failed: {type(exc).__name__}: {exc}")
            log.line("EXIT 1")
            log.line("KERNEL_CHECK failed: not run, because the install failed")
            record.update(install_exit=1, kernel_check="failed: not run, because the install failed")
            _write_record(rec_path, record)
            return 1
        check = subprocess.run([sys.executable, "-m", "promptshield.spike.mamba_check", "--device", dev["device"]],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
        for line in check.stdout.splitlines():
            log.line(line)
        result = check_lines(check.stdout, dev)
        if check.returncode != 0 and result["kernel_check"] == "ok":
            result["kernel_check"] = f"failed: the check exited {check.returncode}"
        record.update(result)
        if result["kernel_check"] != "ok":
            log.line("WHEEL_NOT_SAVED: the kernel check did not pass")
            _write_record(rec_path, record)
            return 1
        if mode == "build":
            import torch

            entry = {"file": wheel.name, "sha256": sha256(wheel), "torch": torch.__version__,
                     "cuda": str(torch.version.cuda), "python": _python(), "gpu": dev["gpu"]}
            try:
                dest = save_wheel(wheel, args.drive / cfg["drive_wheel_dir"] / dev["arch"], entry)
                record["wheel_saved"] = str(dest)
                log.line(f"WHEEL_SAVED {dest}")
                log.line(f'WHEEL_CONFIG_ENTRY "wheels"."{dev["arch"]}": {json.dumps(entry)}')
            except (OSError, StepFailure) as exc:
                log.line(f"WHEEL_NOT_SAVED: {type(exc).__name__}: {exc}")
        _write_record(rec_path, record)
    return 0


def _write_record(path: Path, record: dict) -> None:
    with open(path, "x", encoding="utf-8") as f:
        json.dump(record, f, indent=1, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    sys.exit(main())
