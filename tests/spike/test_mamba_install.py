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


def test_main_refuses_existing_log_or_work_folder(tmp_path, capsys):
    log = tmp_path / "install.log"
    log.write_text("old\n")
    args = ["--log", str(log), "--drive", str(tmp_path / "drive"), "--work", str(tmp_path / "work")]
    assert mamba_install.main(args) == 2 and log.read_text() == "old\n"
    (tmp_path / "work2").mkdir()
    args = ["--log", str(tmp_path / "new.log"), "--drive", str(tmp_path / "drive"), "--work", str(tmp_path / "work2")]
    assert mamba_install.main(args) == 2 and not (tmp_path / "new.log").exists()


class _Proc:
    def __init__(self, returncode, stdout):
        self.returncode, self.stdout = returncode, stdout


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


A100 = {"gpu": "NVIDIA A100-SXM4-40GB", "colab": "A100", "arch": "sm_80", "capability": "8.0", "memory_bytes": 1}


@pytest.fixture(autouse=True)
def _a100(monkeypatch):
    monkeypatch.setattr(mamba_install.gpus, "current", lambda: dict(A100))


def test_main_refuses_an_unsupported_gpu(tmp_path, monkeypatch, capsys):
    def t4():
        raise mamba_install.gpus.UnsupportedGPU("Tesla T4 (sm_75) has no native bf16")

    monkeypatch.setattr(mamba_install.gpus, "current", t4)
    assert _main(tmp_path) == 2
    assert not (tmp_path / "install.log").exists() and not (tmp_path / "work").exists()
    assert "no native bf16" in capsys.readouterr().err


def _main(tmp_path):
    return mamba_install.main(["--log", str(tmp_path / "install.log"), "--drive", str(tmp_path / "drive"),
                               "--work", str(tmp_path / "work")])


def test_failed_kernel_check_saves_no_wheel(tmp_path, monkeypatch):
    """The gate (human condition 2): a failed check leaves Drive untouched and the log says so."""
    monkeypatch.setattr(mamba_install, "install", _fake_install(tmp_path))
    out = "KERNEL_CHECK_DETAIL stage3 float32 dA: max_abs_diff 0.1 (rtol 0.001, atol 0.005) FAIL\n" \
          "KERNEL_CHECK failed: 1 of 32 comparisons outside tolerance: stage3 float32 dA: ...\n"
    monkeypatch.setattr(mamba_install.subprocess, "run", lambda *a, **k: _Proc(1, out))
    assert _main(tmp_path) == 1
    assert not (tmp_path / "drive").exists()
    log = (tmp_path / "install.log").read_text().splitlines()
    assert "EXIT 0" in log and "WHEEL_NOT_SAVED: the kernel check did not pass" in log
    assert log[-2].startswith("KERNEL_CHECK failed: 1 of 32")


def test_failed_install_records_check_not_run(tmp_path, monkeypatch):
    def broken(cfg, log, drive, work, arch):
        raise mamba_install.StepFailure("exit 1: build")

    monkeypatch.setattr(mamba_install, "install", broken)
    assert _main(tmp_path) == 1
    log = (tmp_path / "install.log").read_text().splitlines()
    assert log[-3:] == ["install failed: StepFailure: exit 1: build", "EXIT 1",
                        "KERNEL_CHECK failed: not run, because the install failed"]
    assert not (tmp_path / "drive").exists()


@pytest.mark.ml
def test_passing_kernel_check_saves_the_wheel_with_its_entry(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(mamba_install, "install", _fake_install(tmp_path, seen))
    monkeypatch.setattr(mamba_install.subprocess, "run", lambda *a, **k: _Proc(0, "KERNEL_CHECK ok\n"))
    assert _main(tmp_path) == 0
    assert seen == ["sm_80"]  # the wheel is this GPU's arch, keyed by it on Drive
    saved = tmp_path / "drive/wheels/sm_80/mamba_ssm-2.3.2.post1-cp311-cp311-linux_x86_64.whl"
    assert saved.read_bytes() == b"built"
    entry = json.loads(saved.with_name(saved.name + ".json").read_text())
    assert entry["sha256"] == hashlib.sha256(b"built").hexdigest() and entry["file"] == saved.name
    assert set(entry) == {"file", "sha256", "torch", "cuda", "python", "gpu"} and entry["gpu"] == A100["gpu"]
    log = (tmp_path / "install.log").read_text().splitlines()
    assert f"GPU_ARCH sm_80 {A100['gpu']}" in log
    assert any(line.startswith('WHEEL_CONFIG_ENTRY "wheels"."sm_80": ') for line in log)
