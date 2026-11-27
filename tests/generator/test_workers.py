"""--workers: parallel rendering in spawned processes (spec T18, T19; plan Task 14, review focus 1-2)."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from PIL import Image

from promptshield.generator.assignment import assign_pairs
from promptshield.generator.run import format_counts, main

REPO = Path(__file__).resolve().parents[2]
FAIL_ENV = "PROMPTSHIELD_TEST_FAIL_PAIR"


def generator(out: Path, *args: str, env: dict | None = None, **kwargs) -> subprocess.Popen:
    """The generator CLI in its own process (and session, so a signal reaches only it)."""
    return subprocess.Popen(
        [sys.executable, "-m", "promptshield.generator", "--pairs", "9", "--allow-dirty", "--out", str(out), *args],
        cwd=REPO, env={**os.environ, **(env or {})}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        start_new_session=True, **kwargs,
    )


def pixels(path: Path) -> bytes:
    with Image.open(path) as image:
        return image.convert("RGB").tobytes()


def manifest(out: Path) -> list[dict]:
    return [json.loads(line) for line in (out / "manifest.jsonl").read_text().splitlines()]


def assert_same_dataset(a: Path, b: Path) -> None:
    """Identical decoded pixels (images and debug), labels and manifest, apart from args.workers."""
    ma, mb = manifest(a), manifest(b)
    assert len(ma) == len(mb) == 18
    for ra, rb in zip(ma, mb):
        assert {**ra, "args": None} == {**rb, "args": None}
        assert {**ra["args"], "workers": None} == {**rb["args"], "workers": None}
        for key in ("image", "debug"):
            assert pixels(a / ra[key]) == pixels(b / rb[key]), ra[key]
        assert json.loads((a / ra["label"]).read_text()) == json.loads((b / rb["label"]).read_text())
    assert (a / "audit_report.json").read_bytes() == (b / "audit_report.json").read_bytes()


# ---- fast ----------------------------------------------------------------------------------

def test_format_counts_lists_splits_and_dimensions():
    text = format_counts(assign_pairs(9, 0))
    lines = text.splitlines()
    assert lines[0] == "pairs per split: train 6, val 1, test_id 1, test_ood 1"
    for split in ("train", "val", "test_id", "test_ood"):
        assert any(line.startswith(f"{split} (") for line in lines), split
    assert text.count("  family:") == text.count("  template:") == text.count("  container:") == 4
    assert "test_ood (1 pair)" in text


def test_help_has_no_one_worker_caveat(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "2a-4" not in out and "rendering processes, 1 to 32" in out


# ---- slow: real runs -----------------------------------------------------------------------

@pytest.fixture(scope="module")
def one_worker(tmp_path_factory):
    out = tmp_path_factory.mktemp("w1") / "out"
    assert main(["--pairs", "9", "--workers", "1", "--allow-dirty", "--out", str(out)]) == 0
    return out


@pytest.mark.slow
def test_workers_1_vs_3_identical(one_worker, tmp_path, capsys):
    out = tmp_path / "w3"
    assert main(["--pairs", "9", "--workers", "3", "--allow-dirty", "--out", str(out)]) == 0
    assert_same_dataset(one_worker, out)
    assert manifest(out)[0]["args"] == {"pairs": 9, "seed": 0, "workers": 3}
    assert manifest(one_worker)[0]["args"]["workers"] == 1


@pytest.mark.slow
def test_run_prints_counts(tmp_path, capsys):
    out = tmp_path / "counts"
    assert main(["--pairs", "9", "--workers", "2", "--allow-dirty", "--out", str(out)]) == 0
    stdout = capsys.readouterr().out
    assert format_counts(assign_pairs(9, 0)) in stdout


@pytest.mark.slow
def test_workers_more_than_pairs(one_worker, tmp_path):
    out = tmp_path / "w12"
    assert main(["--pairs", "9", "--workers", "12", "--allow-dirty", "--out", str(out)]) == 0
    assert_same_dataset(one_worker, out)


@pytest.mark.slow
def test_worker_error_fails_run(tmp_path):
    out = tmp_path / "out"
    proc = generator(out, "--workers", "3", env={FAIL_ENV: "4:raise"})
    _, err = proc.communicate(timeout=120)
    assert proc.returncode == 1, err
    assert "pair 4" in err and "forced test failure" in err
    assert not (out / "manifest.jsonl").exists() and not (out / ".manifest.jsonl.tmp").exists()
    assert not (out / "images/00008.png").exists() and not (out / "labels/00009.json").exists()


@pytest.mark.slow
def test_worker_hard_exit_fails_run(tmp_path):
    """A worker that dies without raising (os._exit, like an OOM kill) must not hang the parent."""
    out = tmp_path / "out"
    proc = generator(out, "--workers", "3", env={FAIL_ENV: "4:exit"})
    _, err = proc.communicate(timeout=120)  # a hang fails the test here
    assert proc.returncode == 1, err
    assert "exited with code 3" in err
    assert not (out / "manifest.jsonl").exists()


def _descendants(root: int) -> set[int]:
    table = subprocess.run(["ps", "-A", "-o", "pid=,ppid="], capture_output=True, text=True, check=True).stdout
    children: dict[int, list[int]] = {}
    for line in table.splitlines():
        pid, ppid = map(int, line.split())
        children.setdefault(ppid, []).append(pid)
    found, todo = set(), [root]
    while todo:
        for child in children.get(todo.pop(), []):
            if child not in found:
                found.add(child)
                todo.append(child)
    return found


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True,
                           check=False).stdout.strip()
    return bool(state) and not state.startswith("Z")


@pytest.mark.slow
def test_keyboard_interrupt_terminates_workers(tmp_path):
    """Ctrl-C (SIGINT to the generator) mid-run: workers and their browsers are gone afterwards,
    there's no manifest, and the exit code isn't 0."""
    out = tmp_path / "out"
    proc = generator(out, "--workers", "3")
    deadline = time.monotonic() + 120
    while not (out / "images").is_dir() or not any((out / "images").iterdir()):  # rendering has started
        assert proc.poll() is None, proc.communicate()
        assert time.monotonic() < deadline, "no image after 120 s"
        time.sleep(0.2)
    family = _descendants(proc.pid)
    assert len(family) >= 3  # the workers at least, plus their browser drivers and browsers
    proc.send_signal(signal.SIGINT)
    _, err = proc.communicate(timeout=60)
    assert proc.returncode not in (0, None), err
    assert "interrupted" in err
    assert not (out / "manifest.jsonl").exists() and not (out / ".manifest.jsonl.tmp").exists()
    deadline = time.monotonic() + 15
    while (left := {pid for pid in family if _alive(pid)}) and time.monotonic() < deadline:
        time.sleep(0.2)
    assert not left, subprocess.run(["ps", "-o", "pid,stat,command", "-p", ",".join(map(str, left))],
                                    capture_output=True, text=True, check=False).stdout
