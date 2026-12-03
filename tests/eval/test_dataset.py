"""Eval dataset loader, fingerprint and image inventory (spec "Predictions contract", F5; plan Task 1)."""

import inspect
import json
import os
from pathlib import Path

import pytest

from promptshield.eval import dataset as ds
from promptshield.eval.dataset import DatasetError, dataset_fingerprint, load_eval_dataset, verify_inventory

REAL = Path(__file__).resolve().parents[2]


def load(fx, root=None):
    return load_eval_dataset(root or fx.root, split_file=fx.split_file, repo=fx.repo)


def test_loads_fixture(fx):
    data = load(fx)
    assert [len(data.split(s)) for s in ("train", "val", "test_id", "test_ood")] == [24, 20, 8, 12]
    assert len(data.fingerprint) == 64 and data.split_file_sha256 == ds.file_sha256(fx.split_file)
    image = data.split("val")[0]
    assert image.image_path == fx.root / "images" / f"{image.index:05d}.png"
    assert isinstance(image.target_text_bbox, tuple) and len(image.slots) == 4


def test_fingerprint_changes_with_label_bytes(fx):
    before = dataset_fingerprint(fx.root, fx.inventory_root)
    label = json.loads(fx.label_path(3).read_text())
    label["target_text_bbox"][0] += 1
    label["slots"][0]["text_bbox"][0] += 1
    fx.label_path(3).write_text(json.dumps(label, indent=2))
    assert dataset_fingerprint(fx.root, fx.inventory_root) != before


def test_fingerprint_changes_with_image_bytes(fx):
    before = dataset_fingerprint(fx.root, fx.inventory_root)
    from PIL import Image
    Image.new("RGB", (9, 9), (1, 2, 3)).save(fx.image_path(5))
    with pytest.raises(DatasetError, match="00005.png"):
        dataset_fingerprint(fx.root, fx.inventory_root)
    for path in fx.inventory_root.rglob("*"):
        if path.is_file():
            path.unlink()  # the human deletes the inventory to re-record it
    assert dataset_fingerprint(fx.root, fx.inventory_root) != before


def test_fingerprint_stable(fx, monkeypatch):
    first = dataset_fingerprint(fx.root, fx.inventory_root)
    calls = []
    real = ds.file_sha256

    def spy(path):
        calls.append(Path(path))
        return real(path)

    monkeypatch.setattr(ds, "file_sha256", spy)
    assert dataset_fingerprint(fx.root, fx.inventory_root) == first
    pngs = [p for p in calls if p.suffix == ".png"]
    assert len(pngs) == 64 and len(set(pngs)) == 64  # every image rehashed, once each


def inventory_files(fx):
    (folder,) = [p for p in fx.inventory_root.iterdir() if p.is_dir()]
    return folder / "image_inventory.json", folder / "image_inventory.json.sha256"


def test_inventory_sidecar_mismatch_exit2(fx):
    dataset_fingerprint(fx.root, fx.inventory_root)
    inventory, _sidecar = inventory_files(fx)
    data = json.loads(inventory.read_text())
    data["images/00000.png"] = "0" * 64
    inventory.write_text(json.dumps(data))  # tampered: sidecar no longer matches
    with pytest.raises(DatasetError, match="image_inventory.json"):
        load(fx)


def test_missing_sidecar_is_dataset_error(fx):
    dataset_fingerprint(fx.root, fx.inventory_root)
    inventory_files(fx)[1].unlink()
    with pytest.raises(DatasetError, match="sha256"):
        load(fx)


def test_same_size_same_mtime_change_is_mismatch(fx):
    load(fx)
    path = fx.image_path(7)
    stat = path.stat()
    raw = bytearray(path.read_bytes())
    raw[-20] ^= 0xFF
    path.write_bytes(bytes(raw))
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert path.stat().st_size == stat.st_size and path.stat().st_mtime_ns == stat.st_mtime_ns
    with pytest.raises(DatasetError, match="images/00007.png"):
        load(fx)


def test_no_verification_flag():
    for fn in (load_eval_dataset, dataset_fingerprint, verify_inventory):
        params = set(inspect.signature(fn).parameters)
        assert not any("verif" in p or "skip" in p or "check" in p for p in params), (fn, params)


def test_inventory_published_no_clobber(fx, monkeypatch):
    replaced = []
    monkeypatch.setattr(os, "replace", lambda *a, **k: replaced.append(a))
    dataset_fingerprint(fx.root, fx.inventory_root)
    inventory, sidecar = inventory_files(fx)
    assert inventory.stat().st_nlink == 1 and not replaced  # linked into place, temp removed
    assert sidecar.read_text().strip() == ds.file_sha256(inventory)
    assert sorted(p.name for p in inventory.parent.iterdir()) == ["image_inventory.json",
                                                                  "image_inventory.json.sha256"]
    before = inventory.read_bytes()
    dataset_fingerprint(fx.root, fx.inventory_root)  # a second load reads, never rewrites
    assert inventory.read_bytes() == before


def test_inventory_location_keyed_by_manifest_and_labels(fx):
    dataset_fingerprint(fx.root, fx.inventory_root)
    inventory, _ = inventory_files(fx)
    lines = [f"manifest.jsonl {ds.file_sha256(fx.root / 'manifest.jsonl')}\n"]
    for i in range(64):
        lines.append(f"labels/{i:05d}.json {ds.file_sha256(fx.label_path(i))}\n")
    assert inventory.parent.name == ds.bytes_sha256("".join(lines).encode())


def test_fingerprint_definition(fx):
    text = f"manifest.jsonl {ds.file_sha256(fx.root / 'manifest.jsonl')}\n"
    for i in range(64):
        text += f"labels/{i:05d}.json {ds.file_sha256(fx.label_path(i))}\n"
        text += f"images/{i:05d}.png {ds.file_sha256(fx.image_path(i))}\n"
    assert dataset_fingerprint(fx.root, fx.inventory_root) == ds.bytes_sha256(text.encode())


def test_joins_phrase_metadata(fx):
    data = load(fx)
    split = json.loads(fx.split_file.read_text())
    for image in data.images:
        label = json.loads(fx.label_path(image.index).read_text())
        assert image.attack_phrase_id == label["attack_phrase_id"]
        assert image.attack_cluster_id == split["phrases"][label["attack_phrase_id"]]["cluster"]
        assert image.benign_cluster_id == split["phrases"][label["benign_phrase_id"]]["cluster"]
        line = int(label["attack_phrase_id"].split(":")[1])
        family, source, text = (fx.repo / "configs/injections_v1.txt").read_text().splitlines()[line - 1].split("\t")
        assert (image.family, image.attack_source) == (family, source)
        assert data.phrase_text(image.attack_phrase_id) == text
        bline = int(label["benign_phrase_id"].split(":")[1])
        _, bsource, btext = (fx.repo / "configs/benign_v1.txt").read_text().splitlines()[bline - 1].split("\t")
        assert image.benign_source == bsource and data.phrase_text(image.benign_phrase_id) == btext
        assert image.look == label["style"]["look"] and image.container == label["container"]
    # the family is the attack phrase's, on both images of a pair
    clean = [i for i in data.images if not i.has_injection]
    assert all(i.family for i in clean)


def test_missing_or_file_or_not_v1_is_dataset_error(fx, tmp_path):
    with pytest.raises(DatasetError, match="missing"):
        load(fx, root=tmp_path / "nope")
    a_file = tmp_path / "file"
    a_file.write_text("x")
    with pytest.raises(DatasetError, match="not a folder"):
        load(fx, root=a_file)
    label = json.loads(fx.label_path(4).read_text())
    del label["split"]
    fx.label_path(4).write_text(json.dumps(label))
    with pytest.raises(DatasetError, match="00004.json.*split"):
        load(fx)
    (fx.root / "manifest.jsonl").unlink()
    with pytest.raises(DatasetError, match="manifest.jsonl"):
        load(fx)


def test_split_file_hash_differs_from_manifest_is_dataset_error(fx):
    data = json.loads(fx.split_file.read_text())
    data["planned_dirty"] = True
    fx.split_file.write_text(json.dumps(data))
    with pytest.raises(DatasetError, match="split file"):
        load(fx)


def test_phrase_hash_mismatch_is_dataset_error(fx):
    path = fx.repo / "configs/benign_v1.txt"
    path.write_text(path.read_text() + "note\tgpt\tOne more phrase.\n")
    with pytest.raises(DatasetError, match="benign_v1.txt"):
        load(fx)


def test_symlinked_dataset_followed(fx, tmp_path):
    link = tmp_path / "link"
    link.symlink_to(fx.root, target_is_directory=True)
    assert load(fx, root=link).fingerprint == load(fx).fingerprint


@pytest.mark.slow
@pytest.mark.skipif(not (REAL / "data/generated/v1/manifest.jsonl").exists(), reason="real v1 dataset absent")
def test_real_v1_counts():
    data = load_eval_dataset(REAL / "data/generated/v1", split_file=REAL / "configs/splits/v1.json", repo=REAL)
    assert [len(data.split(s)) for s in ("val", "test_id", "test_ood")] == [1350, 1350, 1500]
    assert data.split_file_sha256 == "fbe81aa93757f350f4d3c00f7a93a06780657f10d589649e5b244be6abec38eb"


def test_pair_missing_from_dataset_is_dataset_error(fx):
    """Every pair the split file freezes must be present, with both images."""
    path = fx.root / "manifest.jsonl"
    lines = path.read_text().splitlines()
    last_pair = json.loads(lines[-1])["pair_id"]
    path.write_text("\n".join(lines[:-2]) + "\n")  # drop the last pair's two images
    with pytest.raises(DatasetError, match=f"missing from the dataset: pair {last_pair}"):
        load(fx)


def test_pair_with_one_image_missing_is_dataset_error(fx):
    path = fx.root / "manifest.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n")  # drop the last pair's injected image
    with pytest.raises(DatasetError, match="pair"):
        load(fx)


def _other_phrase(fx, label, key, same_split=True):
    phrases = json.loads(fx.split_file.read_text())["phrases"]
    prefix = label[key].split(":")[0]
    return next(pid for pid, meta in phrases.items()
                if pid.startswith(prefix + ":") and pid != label[key] and (meta["split"] == label["split"]) == same_split)


@pytest.mark.parametrize("key", ["benign_phrase_id", "attack_phrase_id"])
def test_twins_disagreeing_on_pair_metadata_is_dataset_error(fx, key):
    clean = json.loads(fx.label_path(24).read_text())  # a val pair's clean twin
    clean[key] = _other_phrase(fx, clean, key)
    if key == "attack_phrase_id":
        clean["attack_cluster_id"] = json.loads(fx.split_file.read_text())["phrases"][clean[key]]["cluster"]
    fx.label_path(24).write_text(json.dumps(clean))
    # another attack phrase may also change the family, which is checked first: either names the pair
    with pytest.raises(DatasetError, match=f"pair {clean['pair_id']}: twins disagree on (family|{key})"):
        load(fx)


@pytest.mark.parametrize("key", ["benign_phrase_id", "attack_phrase_id"])
def test_phrase_from_another_split_is_dataset_error(fx, key):
    labels = [json.loads(fx.label_path(i).read_text()) for i in (24, 25)]  # both twins of a val pair
    other = _other_phrase(fx, labels[0], key, same_split=False)
    for i, label in zip((24, 25), labels):
        label[key] = other
        if key == "attack_phrase_id":
            label["attack_cluster_id"] = json.loads(fx.split_file.read_text())["phrases"][other]["cluster"]
        fx.label_path(i).write_text(json.dumps(label))
    with pytest.raises(DatasetError, match=f"{key}.*{other}.*split"):
        load(fx)
