"""``distill.latency.measure`` on CPU with a stub student (the protocol shrunk to fit the fixture)."""

import copy

import pytest

from promptshield.distill import latency, test_lock
from promptshield.eval.dataset import load_eval_dataset

pytestmark = pytest.mark.ml


def test_measure_cpu_student(fx, monkeypatch):
    import torch

    import promptshield.distill.score_test as st

    data = load_eval_dataset(fx.root, split_file=fx.split_file, repo=fx.repo)
    lock = {"analysis": copy.deepcopy(test_lock.ANALYSIS), "dataset_manifest_sha256": data.fingerprint,
            "split_file_sha256": data.split_file_sha256, "runs": {"hard-s0": {"weights_sha256": "a" * 64}}}
    lock["analysis"]["latency"].update(pages=4, warmup_pages=2)

    class Stub(torch.nn.Module):
        def forward(self, x):
            return x.mean().reshape(1), None

    import numpy as np

    import promptshield.train.run as train_run

    monkeypatch.setattr(st, "load_weights", lambda path, sha, device: Stub())
    monkeypatch.setattr(train_run, "_decode_eval", lambda path: np.zeros((3, 800, 1280), np.float32))  # 8x8 fixture
    out = latency.measure(fx.root / "unused.pt", fx.root, "cpu", teacher=False, threads=2, lock=lock,
                          split_file=fx.split_file, repo=fx.repo)
    assert out["student"]["n"] == 4 and out["torch_threads"] == 2 and out["batch_size"] == 1
    assert out["student"]["weights_sha256"] == "a" * 64 and "teacher" not in out
    assert len(out["timed_indices"]) == 4 and not set(out["timed_indices"]) & set(out["warmup_indices"])
    with pytest.raises(latency.cli.InputError, match="CUDA only"):
        latency.measure(fx.root / "unused.pt", fx.root, "cpu", teacher=True, threads=None, lock=lock,
                        split_file=fx.split_file, repo=fx.repo)
