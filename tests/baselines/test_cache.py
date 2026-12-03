"""Shared per-image cache (spec "OCR and the shared cache", F11, F16; amendment 2; plan Task 8)."""

import json
import os
from pathlib import Path

import pytest

from promptshield.baselines.cache import Cache, CacheError, image_hashes_by_index, read_finished
from promptshield.eval.dataset import dataset_fingerprint, verify_inventory

IDENTITY = {"engine": "fake", "engine_version": "1", "model_hashes": {"m": "abc"}}
PAYLOAD = {"page_blocks": [{"text": "hi", "bbox": [0, 0, 2, 2], "conf": 0.9}]}


def _state(fx):
    fp = dataset_fingerprint(fx.root, fx.inventory_root)
    hashes = image_hashes_by_index(verify_inventory(fx.root, fx.inventory_root))
    return fp, hashes


@pytest.fixture
def opened(fx, tmp_path):
    fp, hashes = _state(fx)
    cache = Cache(tmp_path / "cache", IDENTITY).open(fp, hashes)
    yield cache, fp, hashes
    cache.close()


def test_constructor_does_no_io(tmp_path):
    Cache(tmp_path / "nowhere", IDENTITY)
    assert not (tmp_path / "nowhere").exists()


def test_atomic_write_no_partial_visible(opened, monkeypatch):
    cache, fp, hashes = opened
    seen = []
    real_replace = os.replace

    def spy(src, dst):
        # At the moment of the rename the final name must not exist yet (first write) and the temp
        # file must already be complete.
        seen.append((Path(dst).exists(), json.loads(Path(src).read_text(encoding="utf-8"))["index"]))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    cache.write(3, hashes[3], PAYLOAD)
    assert seen == [(False, 3)]
    entry = cache.read(3)
    assert entry["index"] == 3 and entry["image_sha256"] == hashes[3]
    assert entry["dataset_manifest_sha256"] == fp
    assert entry["engine"] == "fake" and entry["page_blocks"] == PAYLOAD["page_blocks"]
    assert cache.temp_count() == 0


def test_valid_entry_skipped(opened):
    cache, _, hashes = opened
    assert not cache.is_done(1, hashes[1])
    cache.write(1, hashes[1], PAYLOAD)
    assert cache.is_done(1, hashes[1])


def test_redo_truncated_wrong_version_wrong_index(opened):
    cache, _, hashes = opened
    for i in (0, 1, 2):
        cache.write(i, hashes[i], PAYLOAD)
    p0 = cache.folder / "00000.json"
    p0.write_bytes(p0.read_bytes()[:20])  # truncated
    p1 = cache.folder / "00001.json"
    p1.write_text(json.dumps({**json.loads(p1.read_text()), "engine_version": "0"}))
    p2 = cache.folder / "00002.json"
    p2.write_text(json.dumps({**json.loads(p2.read_text()), "index": 5}))
    assert [cache.is_done(i, hashes[i]) for i in (0, 1, 2)] == [False, False, False]
    cache.write(0, hashes[0], PAYLOAD)  # redo replaces the invalid entry
    assert cache.is_done(0, hashes[0])


def test_payload_validator_decides_done(fx, tmp_path):
    fp, hashes = _state(fx)
    valid = lambda entry: isinstance(entry.get("page_blocks"), list)
    with Cache(tmp_path / "cache", IDENTITY, validate=valid).open(fp, hashes) as cache:
        cache.write(1, hashes[1], PAYLOAD)
        cache.write(2, hashes[2], {"page_blocks": []})
        cache.write(3, hashes[3], {"something_else": 1})
        assert cache.is_done(1, hashes[1]) and cache.is_done(2, hashes[2])
        assert not cache.is_done(3, hashes[3])


def test_redo_changed_image_sha(opened):
    cache, _, hashes = opened
    cache.write(4, hashes[4], PAYLOAD)
    assert not cache.is_done(4, "0" * 64)


def test_changed_crop_boxes_same_image_redone(fx, tmp_path):
    fp, hashes = _state(fx)
    folder = tmp_path / "cache"
    cache = Cache(folder, IDENTITY).open(fp, hashes)
    cache.write(3, hashes[3], PAYLOAD)
    assert cache.is_done(3, hashes[3])
    cache.close()

    png_before = fx.image_path(3).read_bytes()
    label = json.loads(fx.label_path(3).read_text())
    label["slots"][0]["text_bbox"] = [3, 3, 49, 11]
    fx.label_path(3).write_text(json.dumps(label, indent=2), encoding="utf-8")
    assert fx.image_path(3).read_bytes() == png_before

    fp2, hashes2 = _state(fx)
    assert fp2 != fp and hashes2[3] == hashes[3]
    cache = Cache(folder, IDENTITY).open(fp2, hashes2)
    try:
        assert not cache.is_done(3, hashes2[3])
        cache.write(3, hashes2[3], PAYLOAD)
        assert cache.is_done(3, hashes2[3])
    finally:
        cache.close()


def test_manifest_present_exit2(fx, tmp_path):
    fp, hashes = _state(fx)
    folder = tmp_path / "cache"
    folder.mkdir()
    (folder / "manifest.json").write_text("{}")
    with pytest.raises(CacheError, match="manifest"):
        Cache(folder, IDENTITY).open(fp, hashes)
    assert not (folder / ".lock").exists()


def test_lock_present_exit2_names_file(fx, tmp_path):
    fp, hashes = _state(fx)
    folder = tmp_path / "cache"
    folder.mkdir()
    (folder / ".lock").write_text("someone else\n")
    with pytest.raises(CacheError, match=r"\.lock"):
        Cache(folder, IDENTITY).open(fp, hashes)
    assert (folder / ".lock").read_text() == "someone else\n"


def test_temp_files_ignored_and_counted_never_deleted(opened):
    cache, _, hashes = opened
    stray = cache.folder / ".00002.999.tmp"
    stray.write_text("half")
    cache.write(2, hashes[2], PAYLOAD)
    assert cache.is_done(2, hashes[2])
    assert cache.temp_count() == 1
    cache.write_manifest({"count": 1})
    assert stray.read_text() == "half"


def test_symlink_or_dir_at_entry_path_exit2_untouched(opened, tmp_path):
    cache, _, hashes = opened
    target = tmp_path / "elsewhere.json"
    target.write_text("keep")
    (cache.folder / "00001.json").symlink_to(target)
    (cache.folder / "00002.json").mkdir()
    for i in (1, 2):
        with pytest.raises(CacheError):
            cache.write(i, hashes[i], PAYLOAD)
        with pytest.raises(CacheError):
            cache.is_done(i, hashes[i])
    assert (cache.folder / "00001.json").is_symlink() and target.read_text() == "keep"
    assert (cache.folder / "00002.json").is_dir()


def test_write_refuses_bad_index(opened):
    cache, _, _ = opened
    for bad in (-1, 100000, 999):  # 999 is not in the dataset
        with pytest.raises(CacheError):
            cache.write(bad, "0" * 64, PAYLOAD)


def test_lock_removed_on_exception(fx, tmp_path):
    fp, hashes = _state(fx)
    folder = tmp_path / "cache"
    with pytest.raises(RuntimeError), Cache(folder, IDENTITY).open(fp, hashes):
        assert (folder / ".lock").exists()
        raise RuntimeError("boom")
    assert not (folder / ".lock").exists()
    with pytest.raises(KeyboardInterrupt), Cache(folder, IDENTITY).open(fp, hashes):
        raise KeyboardInterrupt
    assert not (folder / ".lock").exists()


def test_image_hash_differs_from_inventory_exit2(opened):
    cache, _, _ = opened
    with pytest.raises(CacheError, match="inventory"):
        cache.write(1, "f" * 64, PAYLOAD)
    assert not (cache.folder / "00001.json").exists()


def test_manifest_published_no_clobber(opened):
    cache, fp, hashes = opened
    cache.write(0, hashes[0], PAYLOAD)
    cache.write_manifest({"count": 1})
    with pytest.raises(FileExistsError):
        cache.write_manifest({"count": 2})
    cache.close()
    manifest, sha = read_finished(cache.folder)
    assert manifest["count"] == 1 and manifest["dataset_manifest_sha256"] == fp
    assert manifest["engine"] == "fake" and len(sha) == 64


def test_read_finished_refuses_unfinished(tmp_path):
    (tmp_path / "c").mkdir()
    with pytest.raises(CacheError, match="manifest"):
        read_finished(tmp_path / "c")


def test_cache_error_is_exit_2():
    from promptshield.eval import cli

    def body():
        raise CacheError("x")
    assert cli.run(body) == 2
