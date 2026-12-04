"""Task 5: v1 train pair reader, augmentation cost proxy, loader throughput."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from promptshield.spike.configs import SpikeInputError
from promptshield.spike.loader import augment, decode, pair_sample, sample_aug_params, train_pairs


def _dataset(tmp_path: Path, pairs: int = 3, drop: int | None = None, size=(1280, 800)) -> Path:
    root = tmp_path / "v1"
    (root / "images").mkdir(parents=True)
    lines = []
    index = 0
    for pid in range(pairs):
        for inj in (False, True):
            if drop is not None and index == drop:
                index += 1
                continue
            rel = f"images/{index:05d}.png"
            Image.new("RGB", size, (index * 20 % 256, 90, 200)).save(root / rel)
            split = "train" if pid < pairs - 1 else "val"
            lines.append({"index": index, "pair_id": pid, "has_injection": inj, "split": split, "image": rel,
                          "label": f"labels/{index:05d}.json"})
            index += 1
    # one more train pair so 'train' has pairs - 1 + 1 entries
    (root / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
    return root


def test_train_pairs_groups_twins(tmp_path):
    root = _dataset(tmp_path, pairs=4)
    pairs = train_pairs(root)
    assert [p[2] for p in pairs] == [0, 1, 2]  # the last pair is val
    for clean, injected, pid in pairs:
        assert clean.name == f"{2 * pid:05d}.png" and injected.name == f"{2 * pid + 1:05d}.png"


def test_train_pairs_refuses_missing_twin(tmp_path):
    with pytest.raises(SpikeInputError, match="pair 1"):
        train_pairs(_dataset(tmp_path, pairs=3, drop=3))


def test_train_pairs_refuses_missing_dataset(tmp_path):
    with pytest.raises(SpikeInputError):
        train_pairs(tmp_path / "nope")


def test_decode_refuses_wrong_size(tmp_path):
    path = tmp_path / "small.png"
    Image.new("RGB", (640, 400)).save(path)
    with pytest.raises(SpikeInputError, match="1280x800"):
        decode(path)


def test_aug_params_ranges_and_seeded():
    draws = [sample_aug_params(np.random.default_rng([7, i])) for i in range(1000)]
    assert all(0 <= p.dx <= 31 and 0 <= p.dy <= 31 for p in draws)
    assert all(p.jpeg_quality is None or 60 <= p.jpeg_quality <= 95 for p in draws)
    assert all(p.contrast is None or (0.9 <= p.contrast <= 1.1 and -0.1 <= p.brightness <= 0.1) for p in draws)
    assert all(p.blur_sigma is None or 0.3 <= p.blur_sigma <= 0.7 for p in draws)
    rate = sum(p.jpeg_quality is not None for p in draws) / 1000
    assert 0.44 < rate < 0.56
    assert 0.15 < sum(p.blur_sigma is not None for p in draws) / 1000 < 0.25
    assert sample_aug_params(np.random.default_rng([7, 3])) == draws[3]


def test_augment_shape_and_range():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (800, 1280, 3), dtype=np.uint8)
    for i in range(5):
        out = augment(img, sample_aug_params(np.random.default_rng([1, i])))
        assert out.shape == (3, 800, 1280) and out.dtype == np.float32
        assert out.min() >= 0.0 and out.max() <= 1.0


def test_twins_share_params(tmp_path):
    root = _dataset(tmp_path, pairs=2)
    clean, injected, pid = train_pairs(root)[0]
    Image.open(clean).save(injected)  # identical twins
    a, b = pair_sample((clean, injected, pid), np.random.default_rng(5))
    assert np.array_equal(a, b)


@pytest.mark.ml
def test_loader_throughput_reports_workers(tmp_path):
    from promptshield.spike.loader import loader_throughput

    root = _dataset(tmp_path, pairs=9)
    out = loader_throughput(train_pairs(root), num_workers=0, n_updates=2, seed=0, warmup=0)
    assert out["n_images"] == 32 and out["num_workers"] == 0 and out["images_per_s"] > 0


@pytest.mark.ml
def test_real_update_batches_shapes(tmp_path):
    from promptshield.spike.loader import real_update_batches

    root = _dataset(tmp_path, pairs=5)
    batches = real_update_batches(train_pairs(root), num_workers=0, seed=0, device="cpu", pairs_per_update=2)
    for _ in range(3):  # cycles past the 4 train pairs
        b = next(batches)
        assert b.x.shape == (4, 3, 800, 1280) and b.y_img.tolist() == [0.0, 1.0, 0.0, 1.0]
        assert b.y_patch.shape == (4, 25, 40)
