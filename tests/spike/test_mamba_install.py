"""The mamba-ssm build pins, the patch file's provenance, and the install module's gate (DECISIONS 2026-12-05).

Pure Python (CI), except the one test that saves a wheel after a passing check, which reads torch's version."""

import hashlib
import json
from pathlib import Path

import pytest

from promptshield.spike import mamba_install
from promptshield.spike.configs import SpikeInputError

REPO = Path(__file__).resolve().parents[2]
PATCH = REPO / "third_party/mamba-ssm/c++20.patch"


def _cfg(tmp_path: Path, **changes) -> Path:
    data = json.loads((REPO / "configs/step4/mamba_build.json").read_text(encoding="utf-8"))
    data.update(changes)
    path = tmp_path / "mamba_build.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_committed_config_pins_the_committed_patch():
    cfg = mamba_install.load_build_config()
    assert cfg["version"] == "2.3.2.post1" and set(cfg["wheels"]) == {"sm_120", "sm_80", "sm_90", "sm_89"}
    assert cfg["wheels"]["sm_80"] is None and cfg["wheels"]["sm_90"] is None  # not built yet
    # built and kernel-checked on Colab, 2026-12-05 (DECISIONS "Step 4a: re-run result")
    assert cfg["wheels"]["sm_89"]["sha256"] == "4a7fe45d14e58d6e1bc0ccc191fe7e981750d3ba6c338e72895749a5407dd1de"
    assert cfg["wheels"]["sm_120"]["sha256"] == "ab76c3862f3d8c56d8fe96cc3a046ddd2e1fea29a79fe82eb7d0df383a33d5ee"
    assert cfg["sdist_sha256"] == "104cc47e9101e5401a675fa2b784f2952b9b037f3b1dd83b5ac544394e95d028"
    assert cfg["sdist_url"].endswith("/mamba_ssm-2.3.2.post1.tar.gz")
    assert REPO / cfg["patch"] == PATCH
    assert hashlib.sha256(PATCH.read_bytes()).hexdigest() == cfg["patch_sha256"]
    assert cfg["archs"] == ["sm_120", "sm_80", "sm_90", "sm_89"]


def test_patch_header_credits_upstream_and_names_the_source():
    text = PATCH.read_text(encoding="utf-8")
    header = text.split("\n--- a/setup.py", 1)[0]
    cfg = mamba_install.load_build_config()
    assert "state-spaces/mamba" in header and "PR #1000" in header and "pull/1000" in header
    assert cfg["sdist_sha256"] in header and cfg["sdist_url"] in header
    assert "Apache License 2.0" in header and "LICENSE" in header
    license_text = (PATCH.parent / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in license_text and "Version 2.0" in license_text
    assert "Tri Dao, Albert Gu" in license_text


def test_patch_changes_only_the_standard_and_the_gpu_targets():
    """One target per build, named by PROMPTSHIELD_MAMBA_ARCH and limited to the supported GPUs' archs."""
    from promptshield import gpu

    body = PATCH.read_text(encoding="utf-8").split("\n--- a/setup.py", 1)[1]
    removed = [line[1:].strip() for line in body.splitlines() if line.startswith("-") and not line.startswith("---")]
    added = [line[1:].strip() for line in body.splitlines() if line.startswith("+") and not line.startswith("+++")]
    assert sum('"-std=c++17"' in line for line in removed) == 4
    assert sum('"-std=c++20"' in line for line in added) == 4
    assert not any("c++17" in line for line in added)
    gencode = [line for line in added if "arch=compute_" in line]
    assert gencode == ['cc_flag.append("arch=compute_" + _promptshield_arch + ",code=sm_" + _promptshield_arch)']
    allowed = tuple(a.removeprefix("sm_") for a in sorted(gpu.ARCHS, key=lambda a: int(a[3:])))
    assert allowed == ("80", "89", "90", "120")
    assert f"if _promptshield_arch not in ({', '.join(f'{a!r}' for a in allowed)}):".replace("'", '"') in added
    assert '_promptshield_arch = os.environ.get("PROMPTSHIELD_MAMBA_ARCH", "")' in added
    other = [line for line in added if "std=c++20" not in line and "_promptshield_arch" not in line]
    assert all(line.startswith("#") for line in other), other


@pytest.mark.parametrize("change", [
    {"sdist_sha256": "abc"},
    {"wheels": {"sm_120": {"file": "x.whl"}, "sm_80": None, "sm_90": None, "sm_89": None}},
    {"wheels": {"sm_120": {"file": "../x.whl", "sha256": "a" * 64, "torch": "2.15.0", "cuda": "13.2",
                           "python": "3.11", "gpu": "g"}, "sm_80": None, "sm_90": None, "sm_89": None}},
    {"wheels": {"sm_120": None, "sm_80": None, "sm_89": None}},
    {"archs": ["sm_120", "sm_89"]},
    {"extra": 1},
])
def test_build_config_refuses(tmp_path, change):
    with pytest.raises(SpikeInputError):
        mamba_install.load_build_config(_cfg(tmp_path, **change))


def test_build_config_accepts_a_recorded_wheel(tmp_path):
    wheel = {"file": "mamba_ssm-2.3.2.post1-cp311-cp311-linux_x86_64.whl", "sha256": "a" * 64, "torch": "2.15.0",
             "cuda": "13.2", "python": "3.11", "gpu": "NVIDIA A100-SXM4-40GB"}
    wheels = {"sm_120": None, "sm_80": wheel, "sm_90": None, "sm_89": None}
    assert mamba_install.load_build_config(_cfg(tmp_path, wheels=wheels))["wheels"]["sm_80"] == wheel


def test_nvcc_version_parse():
    out = "nvcc: NVIDIA (R) Cuda compiler driver\nCuda compilation tools, release 13.0, V13.0.88\n"
    assert mamba_install.nvcc_cuda_version(out) == "13.0"
    with pytest.raises(mamba_install.StepFailure):
        mamba_install.nvcc_cuda_version("command not found")


def test_constraints_and_changed_packages():
    before = mamba_install.constraints_from_freeze("torch==2.15.0\n-e file:///content/promptshield\nnumpy==2.3.1\n"
                                                   "foo @ file:///x\n")
    assert before == ["numpy==2.3.1", "torch==2.15.0"]
    assert mamba_install.changed_packages(before, ["numpy==2.3.1", "torch==2.15.0", "einops==0.8.2"]) == []
    assert mamba_install.changed_packages(before, ["numpy==2.3.1", "torch==2.14.1"]) == ["torch==2.15.0"]


def test_save_wheel_never_overwrites_and_checks_the_copy(tmp_path):
    wheel = tmp_path / "build/m-1.0-cp311-cp311-linux_x86_64.whl"
    wheel.parent.mkdir()
    wheel.write_bytes(b"wheel bytes")
    entry = {"file": wheel.name, "sha256": hashlib.sha256(b"wheel bytes").hexdigest()}
    drive = tmp_path / "drive/wheels"
    dest = mamba_install.save_wheel(wheel, drive, entry)
    assert dest.read_bytes() == b"wheel bytes"
    assert json.loads((drive / f"{wheel.name}.json").read_text()) == entry
    assert sorted(p.name for p in drive.iterdir()) == [wheel.name, f"{wheel.name}.json"]
    with pytest.raises(FileExistsError):
        mamba_install.save_wheel(wheel, drive, entry)
    assert dest.read_bytes() == b"wheel bytes"
    with pytest.raises(mamba_install.StepFailure):
        mamba_install.save_wheel(wheel, tmp_path / "other", {**entry, "sha256": "0" * 64})
    assert not any((tmp_path / "other").iterdir())


A100 = {"gpu": "NVIDIA A100-SXM4-40GB", "colab": "A100", "arch": "sm_80", "capability": "8.0", "index": 0,
        "device": "cuda:0", "uuid": "GPU-a100", "memory_bytes": 1}
SID = "20261205T120000Z-abcdef01"


def _session(tmp_path: Path, device: dict | None = None) -> Path:
    """A session folder started on this (fake) A100; no boot id, as on the Mac."""
    folder = tmp_path / "sessions" / SID
    folder.mkdir(parents=True)
    (folder / "session.json").write_text(json.dumps({"session_id": SID, "boot_id": None, "device": device or A100,
                                                     "git": {"commit": "c" * 40, "dirty": False}}))
    return folder


@pytest.fixture(autouse=True)
def _a100(monkeypatch):
    monkeypatch.setattr(mamba_install.gpus, "resolve", lambda device="cuda": dict(A100))
    monkeypatch.setattr(mamba_install, "installed_extension", lambda: (Path("selective_scan_cuda.so"), "e" * 64))


def _main(tmp_path, folder=None):
    folder = folder or _session(tmp_path)
    return mamba_install.main(["--session", str(folder), "--drive", str(tmp_path / "drive"),
                               "--work", str(tmp_path / "work")])


def _record(tmp_path):
    return json.loads((tmp_path / "sessions" / SID / "mamba_install.json").read_text())


def test_main_refuses_existing_log_or_work_folder(tmp_path):
    folder = _session(tmp_path)
    (folder / "mamba_install.log").write_text("old\n")
    assert _main(tmp_path, folder) == 2 and (folder / "mamba_install.log").read_text() == "old\n"
    (folder / "mamba_install.log").unlink()
    (tmp_path / "work").mkdir()
    assert _main(tmp_path, folder) == 2 and not (folder / "mamba_install.log").exists()


def test_main_refuses_an_unsupported_gpu_or_another_vm(tmp_path, monkeypatch, capsys):
    def t4(device="cuda"):
        raise mamba_install.gpus.UnsupportedGPU("Tesla T4 (sm_75) has no native bf16")

    folder = _session(tmp_path)
    monkeypatch.setattr(mamba_install.gpus, "resolve", t4)
    assert _main(tmp_path, folder) == 2
    assert not (folder / "mamba_install.log").exists() and not (tmp_path / "work").exists()
    assert "no native bf16" in capsys.readouterr().err
    monkeypatch.setattr(mamba_install.gpus, "resolve", lambda device="cuda": dict(A100))
    monkeypatch.setattr(mamba_install.sessions, "boot_id", lambda path=None: "another-vm")
    assert _main(tmp_path, folder) == 2 and not (folder / "mamba_install.log").exists()


class _Proc:
    def __init__(self, returncode, stdout, stderr=""):
        self.returncode, self.stdout, self.stderr = returncode, stdout, stderr


def _fake_install(tmp_path, seen=None):
    wheel = tmp_path / "dist/mamba_ssm-2.3.2.post1-cp311-cp311-linux_x86_64.whl"
    wheel.parent.mkdir()
    wheel.write_bytes(b"built")

    def install(cfg, log, drive, work, arch):
        if seen is not None:
            seen.append(arch)
        log.line("built and installed (fake)")
        return wheel, "build"

    return install


def _check_output(n_ok=64, failing=0, device="KERNEL_CHECK_DEVICE cuda:0 NVIDIA A100-SXM4-40GB sm_80"):
    """The checker's output: one distinct detail line per expected case, the first ``failing`` of them
    FAIL, cut to ``n_ok + failing`` lines."""
    cases = sorted(mamba_install.expected_cases())[:n_ok + failing]
    lines = [f"KERNEL_CHECK_DETAIL {c} {d} {t}: max_abs_diff 0.1 worst_ratio {'9' if i < failing else '0.5'} "
             f"(rtol 0.001, atol 0.005) dtype float32 {'FAIL' if i < failing else 'ok'}"
             for i, (c, d, t) in enumerate(cases)]
    end = "KERNEL_CHECK ok" if not failing else f"KERNEL_CHECK failed: {failing} of {n_ok + failing}"
    return f"{device}\n" + "\n".join(lines) + f"\n{end}\n"


def test_check_lines_requires_the_distinct_cases_and_the_device():
    """Codex re-check P3: 64 copies of one passing line, a missing or repeated case, or another device
    is not a pass."""
    assert mamba_install.check_lines(_check_output(), A100)["kernel_check"] == "ok"
    one = _check_output(1).splitlines()
    copies = "\n".join([one[0], *[one[1]] * 64, "KERNEL_CHECK ok"])
    assert mamba_install.check_lines(copies, A100)["kernel_check"] == "failed: repeated comparison cases"
    lines = _check_output().splitlines()
    swapped = "\n".join([*lines[:-2], lines[1], lines[-1]])  # one case repeated, the last missing
    assert mamba_install.check_lines(swapped, A100)["kernel_check"] == "failed: repeated comparison cases"
    unknown = _check_output().replace("stage3 float32 dA:", "stage9 float32 dA:")
    assert mamba_install.check_lines(unknown, A100)["kernel_check"].startswith("failed: incomplete, 63 of 64")
    other = _check_output(device="KERNEL_CHECK_DEVICE cuda:1 NVIDIA A100-SXM4-40GB sm_80")
    assert "reported device" in mamba_install.check_lines(other, A100)["kernel_check"]
    twice = _check_output().replace("sm_80\n", "sm_80\nKERNEL_CHECK_DEVICE cuda:0 NVIDIA A100-SXM4-40GB sm_80\n", 1)
    assert "reported device" in mamba_install.check_lines(twice, A100)["kernel_check"]


def test_failed_kernel_check_saves_no_wheel(tmp_path, monkeypatch):
    """The gate (human condition 2): a failed check leaves Drive untouched; the log and the record say so."""
    monkeypatch.setattr(mamba_install, "install", _fake_install(tmp_path))
    monkeypatch.setattr(mamba_install.subprocess, "run", lambda *a, **k: _Proc(1, _check_output(63, 1)))
    assert _main(tmp_path) == 1
    assert not (tmp_path / "drive").exists()
    log = (tmp_path / "sessions" / SID / "mamba_install.log").read_text().splitlines()
    assert "EXIT 0" in log and "WHEEL_NOT_SAVED: the kernel check did not pass" in log
    rec = _record(tmp_path)
    assert rec["install_exit"] == 0 and rec["kernel_check"].startswith("failed: 1 of 64") and len(rec["failing"]) == 1


def test_incomplete_kernel_check_is_not_a_pass(tmp_path, monkeypatch):
    """Codex P1: 'KERNEL_CHECK ok' after fewer than all 64 comparisons doesn't count."""
    monkeypatch.setattr(mamba_install, "install", _fake_install(tmp_path))
    monkeypatch.setattr(mamba_install.subprocess, "run", lambda *a, **k: _Proc(0, _check_output(32)))
    assert _main(tmp_path) == 1
    rec = _record(tmp_path)
    assert rec["kernel_check"] != "ok" and rec["comparisons"] == 32 and not (tmp_path / "drive").exists()


def test_failed_install_records_check_not_run(tmp_path, monkeypatch):
    def broken(cfg, log, drive, work, arch):
        raise mamba_install.StepFailure("exit 1: build")

    monkeypatch.setattr(mamba_install, "install", broken)
    assert _main(tmp_path) == 1
    log = (tmp_path / "sessions" / SID / "mamba_install.log").read_text().splitlines()
    assert log[-3:] == ["install failed: StepFailure: exit 1: build", "EXIT 1",
                        "KERNEL_CHECK failed: not run, because the install failed"]
    assert _record(tmp_path)["install_exit"] == 1 and not (tmp_path / "drive").exists()


@pytest.mark.ml
def test_passing_kernel_check_saves_the_wheel_with_its_entry(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(mamba_install, "install", _fake_install(tmp_path, seen))
    calls = []
    monkeypatch.setattr(mamba_install.subprocess, "run", lambda cmd, **k: calls.append(cmd) or _Proc(0, _check_output()))
    assert _main(tmp_path) == 0
    assert seen == ["sm_80"] and calls[0][-2:] == ["--device", "cuda:0"]  # the session's device
    saved = tmp_path / "drive/wheels/sm_80/mamba_ssm-2.3.2.post1-cp311-cp311-linux_x86_64.whl"
    assert saved.read_bytes() == b"built"
    entry = json.loads(saved.with_name(saved.name + ".json").read_text())
    assert entry["sha256"] == hashlib.sha256(b"built").hexdigest() and entry["file"] == saved.name
    assert set(entry) == {"file", "sha256", "torch", "cuda", "python", "gpu"} and entry["gpu"] == A100["gpu"]
    log = (tmp_path / "sessions" / SID / "mamba_install.log").read_text().splitlines()
    assert f"GPU_ARCH sm_80 {A100['gpu']} (cuda:0)" in log
    assert any(line.startswith('WHEEL_CONFIG_ENTRY "wheels"."sm_80": ') for line in log)
    rec = _record(tmp_path)
    assert rec["session_id"] == SID and rec["device"]["uuid"] == "GPU-a100" and rec["install_exit"] == 0
    assert rec["kernel_check"] == "ok" and rec["comparisons"] == 64 and rec["extension"]["sha256"] == "e" * 64


def _wheel(tmp_path: Path, so: bytes = b"\x7fELF fake") -> Path:
    import zipfile

    wheel = tmp_path / "w" / "mamba_ssm-2.3.2.post1-cp311-cp311-linux_x86_64.whl"
    wheel.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(wheel, "w") as z:
        z.writestr("selective_scan_cuda.cpython-311-x86_64-linux-gnu.so", so)
        z.writestr("mamba_ssm/__init__.py", "")
    return wheel


def test_listed_targets_keep_suffixes_and_refuse_unread_lines():
    elf = "ELF file    1: selective_scan_cuda.1.sm_89.cubin\nELF file    2: selective_scan_cuda.2.sm_89.cubin\n"
    assert mamba_install.listed_targets(elf, "elf") == {"sm_89"}
    assert mamba_install.listed_targets("", "elf") == set() == mamba_install.listed_targets("\n", "ptx")
    assert mamba_install.listed_targets("ELF file 1: x.1.sm_90a.cubin", "elf") == {"sm_90a"}
    assert mamba_install.listed_targets("ELF file 1: x.1.sm_120f.cubin", "elf") == {"sm_120f"}
    assert mamba_install.listed_targets("PTX file 1: x.1.sm_89.ptx", "ptx") == {"sm_89"}
    for bad, kind in (("PTX file 1: x.1.sm_89.ptx", "elf"), ("ELF file 1: x.1.sm_89.cubin", "ptx"),
                      ("ELF file 1: x.cubin", "elf"), ("garbage", "elf"), ("ELF file 1: x.1.sm_89.cubin.bak", "elf")):
        with pytest.raises(mamba_install.StepFailure, match="can't read"):
            mamba_install.listed_targets(bad, kind)


def _listing(elf: str, ptx: str = ""):
    calls = []

    def fake(so, kind):
        calls.append(kind)
        return elf if kind == "elf" else ptx

    return fake, calls


@pytest.mark.parametrize(("elf", "ptx", "match"), [
    ("ELF file 1: s.1.sm_80.cubin\n", "", r"compiled for \['sm_80'\], this GPU is sm_89"),
    ("ELF file 1: s.1.sm_89.cubin\nELF file 2: s.2.sm_80.cubin\n", "", r"compiled for \['sm_80', 'sm_89'\]"),
    ("ELF file 1: s.1.sm_89a.cubin\n", "", r"compiled for \['sm_89a'\]"),
    ("", "", "no CUDA target"),
    ("ELF file 1: s.1.sm_89.cubin\n", "PTX file 1: s.1.sm_80.ptx\n", r"also carries PTX for \['sm_80'\]"),
    ("ELF file 1: s.1.sm_89.cubin\n", "PTX file 1: s.1.sm_89.ptx\n", r"also carries PTX for \['sm_89'\]"),
])
def test_wrong_or_extra_targets_are_refused(tmp_path, monkeypatch, elf, ptx, match):
    """Codex P2 and re-check P2: ELF and PTX in separate calls; exactly the native target, no extras."""
    fake, _ = _listing(elf, ptx)
    monkeypatch.setattr(mamba_install, "_cuobjdump", fake)
    with pytest.raises(mamba_install.StepFailure, match=match):
        mamba_install.wheel_targets(_wheel(tmp_path), "sm_89")


def test_exact_target_passes_with_separate_listings(tmp_path, monkeypatch):
    fake, calls = _listing("ELF file 1: s.1.sm_120.cubin\nELF file 2: s.2.sm_120.cubin\n")
    monkeypatch.setattr(mamba_install, "_cuobjdump", fake)
    assert mamba_install.wheel_targets(_wheel(tmp_path), "sm_120") == ["sm_120"]
    assert calls == ["elf", "ptx"]
    fake, _ = _listing("ELF file 1: s.1.sm_120f.cubin\n")
    monkeypatch.setattr(mamba_install, "_cuobjdump", fake)
    with pytest.raises(mamba_install.StepFailure, match=r"compiled for \['sm_120f'\]"):
        mamba_install.wheel_targets(_wheel(tmp_path), "sm_120")


def test_cuobjdump_is_called_once_per_listing(tmp_path, monkeypatch):
    seen = []

    def run(cmd, **k):
        seen.append(cmd[1:-1])
        if cmd[1] == "--list-ptx":
            return _Proc(255, "", "cuobjdump info    : File 'x.so' does not contain device code")
        return _Proc(0, "ELF file 1: s.1.sm_89.cubin\n")

    monkeypatch.setattr(mamba_install.subprocess, "run", run)
    assert mamba_install._cuobjdump(Path("x.so"), "elf") == "ELF file 1: s.1.sm_89.cubin\n"
    assert mamba_install._cuobjdump(Path("x.so"), "ptx") == ""  # no PTX is an empty listing
    assert seen == [["--list-elf"], ["--list-ptx"]]
    monkeypatch.setattr(mamba_install.subprocess, "run", lambda cmd, **k: _Proc(1, "", "boom"))
    with pytest.raises(mamba_install.StepFailure, match="--list-elf failed"):
        mamba_install._cuobjdump(Path("x.so"), "elf")


@pytest.mark.ml
def test_wrong_target_wheel_with_matching_digest_is_refused(tmp_path, monkeypatch):
    """Codex P2: an sm_80 wheel pinned under sm_89 passes the digest check but not the target check."""
    wheel = _wheel(tmp_path)
    drive = tmp_path / "drive"
    (drive / "wheels/sm_89").mkdir(parents=True)
    (drive / "wheels/sm_89" / wheel.name).write_bytes(wheel.read_bytes())
    import torch

    cfg = mamba_install.load_build_config()
    cfg["wheels"] = {**cfg["wheels"], "sm_89": {"file": wheel.name, "sha256": mamba_install.sha256(wheel),
                                                "torch": torch.__version__, "cuda": str(torch.version.cuda),
                                                "python": mamba_install._python(), "gpu": "NVIDIA L4"}}
    path = mamba_install._from_drive(cfg, drive, "sm_89")  # the digest and versions pass
    monkeypatch.setattr(mamba_install, "_cuobjdump", _listing("ELF file 1: selective_scan_cuda.1.sm_80.cubin\n")[0])
    with pytest.raises(mamba_install.StepFailure, match=r"compiled for \['sm_80'\], this GPU is sm_89"):
        mamba_install.wheel_targets(path, "sm_89")


def test_extension_in_wheel_and_refusals(tmp_path):
    wheel = _wheel(tmp_path, b"so bytes")
    name, data = mamba_install.extension_in_wheel(wheel)
    assert name.startswith("selective_scan_cuda") and data == b"so bytes"
    import zipfile

    empty = tmp_path / "empty.whl"
    with zipfile.ZipFile(empty, "w") as z:
        z.writestr("mamba_ssm/__init__.py", "")
    with pytest.raises(mamba_install.StepFailure, match="expected one selective_scan_cuda"):
        mamba_install.extension_in_wheel(empty)


def test_install_replaces_and_verifies_the_extension(tmp_path, monkeypatch):
    """Codex P1: the wheel is installed with --reinstall-package, and the installed extension must be the
    wheel's; a leftover same-version extension with other bytes fails the install."""
    wheel = _wheel(tmp_path, b"new extension")
    cmds = []

    class Log:
        def line(self, text):
            pass

        def run(self, cmd, **k):
            cmds.append(cmd)
            return ""

    monkeypatch.setattr(mamba_install, "_build", lambda *a, **k: wheel)
    monkeypatch.setattr(mamba_install, "wheel_targets", lambda w, arch: [arch])
    monkeypatch.setattr(mamba_install.shutil, "which", lambda name: "/usr/bin/uv")
    good = hashlib.sha256(b"new extension").hexdigest()
    monkeypatch.setattr(mamba_install, "installed_extension", lambda: (Path("selective_scan_cuda.so"), good))
    cfg = mamba_install.load_build_config()
    work = tmp_path / "work"
    work.mkdir()
    assert mamba_install.install(cfg, Log(), tmp_path / "drive", work, "sm_80") == (wheel, "build")
    install_cmd = next(c for c in cmds if str(wheel) in c)
    assert "--reinstall-package" in install_cmd and install_cmd[install_cmd.index("--reinstall-package") + 1] == "mamba-ssm"
    monkeypatch.setattr(mamba_install, "installed_extension", lambda: (Path("selective_scan_cuda.so"), "0" * 64))
    with pytest.raises(mamba_install.StepFailure, match="is not the wheel's"):
        mamba_install.install(cfg, Log(), tmp_path / "drive", work, "sm_80")
