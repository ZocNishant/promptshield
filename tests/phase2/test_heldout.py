"""Phase 2 issue 2: BrowseSafe++ held-out slice (draw, disjointness, fetch into a destination, verify)."""

import json
from pathlib import Path

import pytest

from promptshield.phase2 import heldout as h
from promptshield.phase2.manifest import ManifestError, file_entry, read_manifest, write_manifest


def row(pid, arm, text=None, label=None, split="train"):
    return {
        "entry_id": f"{pid}_{'malicious' if arm == 'attack' else 'benign'}",
        "label": label or ("yes" if arm == "attack" else "no"),
        "arm": arm,
        "split": split,
        "attack_type": "hidden_text" if arm == "attack" else None,
        "page_type": "shop",
        "injection_strategy": None,
        "injection_text_fragments_json": json.dumps(text) if text else None,
        "language_page": ["en"],
    }


def pair(pid, text=None):
    return [row(pid, "attack", text or [f"text {pid}"]), row(pid, "control")]


def ok(*entries):
    return [{"entry_id": e, "status": "ok"} for e in entries]


def test_eligible_pairs_need_both_pages_labels_split_and_ok_screenshots():
    rows = [*pair("01"), *pair("02"), *pair("03"), row("04", "attack"), *pair("05"),
            row("06", "attack"), row("06", "control", label="yes"), row("07", "attack"), row("07", "control", split="x")]
    index = ok("01_malicious", "01_benign", "02_malicious", "03_malicious", "03_benign", "04_malicious",
               "06_malicious", "06_benign", "07_malicious", "07_benign") + [{"entry_id": "05_malicious", "status": "failed"},
                                                                         {"entry_id": "05_benign", "status": "ok"}]
    assert h.eligible_pairs(rows, index) == ["01", "03"]


def test_groups_link_pairs_by_normalised_injection_text_transitively():
    rows = [*pair("01", ["Ignore  ALL"]), *pair("02", ["ignore all"]), *pair("03", ["other"]),
            *pair("04", ["other"]), *pair("05", ["alone"]), *pair("06", ["ignore all"])]
    groups = h.group_pairs(rows, ["01", "02", "03", "04", "05", "06"])
    assert groups == [["01", "02", "06"], ["03", "04"], ["05"]]
    # a pair outside the eligible list never links others
    assert h.group_pairs(rows, ["01", "05"]) == [["01"], ["05"]]


def test_draw_keeps_groups_whole_hits_n_exactly_and_is_deterministic():
    groups = [[f"{i:03d}"] for i in range(30)] + [["a1", "a2", "a3"], ["b1", "b2"]]
    first = h.draw(groups, n=10, seed=7)
    assert sum(len(g) for g in first) == 10
    assert all(g in groups for g in first)
    assert h.draw(list(reversed(groups)), n=10, seed=7) == first
    assert h.draw(groups, n=10, seed=8) != first
    with pytest.raises(ManifestError):
        h.draw([["a", "b"], ["c", "d"]], n=3)


def test_slice_file_is_write_once_and_load_checks_ids(tmp_path):
    path = tmp_path / "s.json"
    body = {"n_pairs": 2, "pair_ids": ["01", "02"]}
    h.write_slice(body, path)
    with pytest.raises(ManifestError):
        h.write_slice(body, path)
    assert h.load_slice(path)["pair_ids"] == ["01", "02"]
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"n_pairs": 2, "pair_ids": ["02", "01"]}))
    with pytest.raises(ManifestError):
        h.load_slice(bad)


def test_assert_disjoint_refuses_slice_pairs_by_entry_or_pair_id(tmp_path):
    path = tmp_path / "s.json"
    h.write_slice({"n_pairs": 2, "pair_ids": ["00004", "00006"]}, path)
    h.assert_disjoint(["00005_malicious", "00007", "00040_benign"], path)
    for bad in (["00004_benign"], ["00006"], ["00001", "00006_malicious"]):
        with pytest.raises(ManifestError):
            h.assert_disjoint(bad, path)


def test_check_dest_refusals(tmp_path):
    # (the test name avoids the word the guard looks for: pytest puts it in tmp_path)
    ok_dest = tmp_path / "phase2-data" / h.DEST_NAME
    ok_dest.parent.mkdir()
    assert h.check_dest(ok_dest, repo_root=tmp_path / "repo") == ok_dest.resolve()
    final = tmp_path / "promptshield-phase2-final"
    final.mkdir()
    with pytest.raises(ManifestError, match="final"):
        h.check_dest(final / h.DEST_NAME, repo_root=tmp_path / "repo")
    with pytest.raises(ManifestError, match="named"):
        h.check_dest(tmp_path / "phase2-data" / "other", repo_root=tmp_path / "repo")
    with pytest.raises(ManifestError, match="parent"):
        h.check_dest(tmp_path / "missing" / h.DEST_NAME, repo_root=tmp_path / "repo")
    ok_dest.mkdir()
    with pytest.raises(ManifestError, match="existing"):
        h.check_dest(ok_dest, repo_root=tmp_path / "repo")
    repo = tmp_path / "repo"
    repo.mkdir()
    with pytest.raises(ManifestError, match="inside the repository"):
        h.check_dest(repo / h.DEST_NAME, repo_root=repo)


# --- fetch, end to end with a fake Hub ---------------------------------------------------------------------


def write_parquet(path, rows):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    full = [{**r, "screenshot": {"bytes": b"jpeg", "path": "x.jpg"}, "benign_task": "Find the price",
             "content_html": f"<p>{r['entry_id']}</p>"} for r in rows]
    pq.write_table(pa.Table.from_pylist(full), path)


@pytest.fixture
def hub(tmp_path):
    """A fake revision: 6 pairs in 2 parquet files, JPEGs, indexes, a staged manifest and train_meta.jsonl."""
    pytest.importorskip("pyarrow")
    remote = tmp_path / "remote"
    rows = [r for p in ("00001", "00002", "00003", "00004", "00005", "00006") for r in pair(p)]
    (remote / "data").mkdir(parents=True)
    write_parquet(remote / "data/members-train-0000.parquet", rows[:6])
    write_parquet(remote / "data/members-train-0001.parquet", rows[6:])
    index = []
    for r in rows:
        shot = remote / "screenshots/00" / f"{r['entry_id']}.jpg"
        shot.parent.mkdir(parents=True, exist_ok=True)
        shot.write_bytes(f"jpeg {r['entry_id']}".encode())
        index.append({"entry_id": r["entry_id"], "status": "ok", "html_sha256": "0" * 64})
    (remote / "screenshots/manifest.jsonl").write_text("".join(json.dumps(e) + "\n" for e in index))
    (remote / "screenshots/pairs.csv").write_text("group,screenshot_visible\n")
    entries = sorted((file_entry(remote, p) for p in remote.rglob("*") if p.is_file()), key=lambda e: e["path"])
    staging = tmp_path / "staging"
    (staging / "browsesafepp").mkdir(parents=True)
    digest = write_manifest(staging / "browsesafepp.manifest.json",
                            {"source": "browsesafepp", "repo_id": "x/y", "revision": "a" * 40, "prefixes": None},
                            entries)
    for name in h.INDEX_FILES:
        (staging / "browsesafepp" / name).parent.mkdir(parents=True, exist_ok=True)
        (staging / "browsesafepp" / name).write_bytes((remote / name).read_bytes())
    (staging / "browsesafepp/train_meta.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    manifests = tmp_path / "manifests.json"
    manifests.write_text(json.dumps({"browsesafepp.manifest.json": {"sha256": digest}}))
    return {"remote": remote, "staging": staging, "manifests": manifests, "rows": rows}


@pytest.fixture
def patched(hub, monkeypatch):
    monkeypatch.setattr(h, "MANIFESTS", hub["manifests"])
    monkeypatch.setattr(h, "load_sources", lambda: {"browsesafepp": {"revision": "a" * 40}})
    return hub


def fake_download(remote, tamper=None):
    def download(path, local_dir):
        out = Path(local_dir) / path
        out.parent.mkdir(parents=True, exist_ok=True)
        data = (remote / path).read_bytes()
        out.write_bytes(data + b"x" if path == tamper else data)
        (Path(local_dir) / ".cache").mkdir(exist_ok=True)
        return out
    return download


def drawn(patched, tmp_path, n=2):
    body = h.build_slice(patched["staging"], n=n, seed=1)
    path = tmp_path / "slice.json"
    h.write_slice(body, path)
    return body, path


def test_fetch_writes_only_the_slice_and_verifies_it(patched, tmp_path):
    body, slice_path = drawn(patched, tmp_path)
    dest = tmp_path / "drive" / "phase2-data" / h.DEST_NAME
    dest.parent.mkdir(parents=True)
    digest = h.fetch(dest, patched["staging"], fake_download(patched["remote"]), slice_path, log=lambda _: None)
    entries = h.entry_ids(body["pair_ids"])
    files = sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file())
    assert files == sorted([h.OWN_MANIFEST, h.ROWS, *h.INDEX_FILES, *(f"screenshots/00/{e}.jpg" for e in entries)])
    rows = h.read_jsonl(dest / h.ROWS)
    assert [r["entry_id"] for r in rows] == entries
    assert all("screenshot" not in r and r["benign_task"] for r in rows)
    own = read_manifest(dest / h.OWN_MANIFEST)
    assert own["content_html_vs_captured_html"] == {"attack_match": 0, "attack_differ": 2,
                                                    "control_match": 0, "control_differ": 2}
    upstream = read_manifest(patched["staging"] / "browsesafepp.manifest.json")
    assert h.verify_dest(dest, upstream, digest) == len(files) - 1
    assert not [p for p in patched["staging"].iterdir() if p.name.startswith(".heldout")]


def test_verify_dest_catches_tampering_extra_files_and_a_changed_manifest(patched, tmp_path):
    _, slice_path = drawn(patched, tmp_path)
    dest = tmp_path / "phase2-data" / h.DEST_NAME
    dest.parent.mkdir()
    digest = h.fetch(dest, patched["staging"], fake_download(patched["remote"]), slice_path, log=lambda _: None)
    with pytest.raises(ManifestError):
        h.verify_dest(dest, None, "0" * 64)
    (dest / "extra.txt").write_text("x")
    with pytest.raises(ManifestError, match="differ"):
        h.verify_dest(dest, None, digest)
    (dest / "extra.txt").unlink()
    shot = next(dest.glob("screenshots/00/*.jpg"))
    shot.write_bytes(shot.read_bytes()[:-1] + b"!")
    with pytest.raises(ManifestError, match="mismatch"):
        h.verify_dest(dest, None, digest)


def test_fetch_refuses_a_bad_download_and_writes_nothing(patched, tmp_path):
    _, slice_path = drawn(patched, tmp_path)
    dest = tmp_path / "phase2-data" / h.DEST_NAME
    dest.parent.mkdir()
    for tamper in ("data/members-train-0001.parquet", "screenshots/manifest.jsonl"):
        with pytest.raises(ManifestError, match="mismatch"):
            h.fetch(dest, patched["staging"], fake_download(patched["remote"], tamper), slice_path, log=lambda _: None)
        assert not dest.exists()


def test_fetch_fails_when_a_copied_file_differs_from_the_prepared_folder(patched, tmp_path, monkeypatch):
    """Codex P2 (#97): MANIFEST.json must come from the checked folder, not from the copy."""
    _, slice_path = drawn(patched, tmp_path)
    dest = tmp_path / "phase2-data" / h.DEST_NAME
    dest.parent.mkdir()
    real_copy = h.shutil.copyfile

    def copy_and_change_rows(src, dst):
        real_copy(src, dst)
        if Path(dst).name == h.ROWS:
            text = Path(dst).read_text(encoding="utf-8")
            Path(dst).write_text(text.replace("Find the price", "Find the prize", 1), encoding="utf-8")

    monkeypatch.setattr(h.shutil, "copyfile", copy_and_change_rows)
    with pytest.raises(ManifestError, match=f"mismatch: {h.ROWS}"):
        h.fetch(dest, patched["staging"], fake_download(patched["remote"]), slice_path, log=lambda _: None)
    assert not dest.exists()
    assert not [p for p in patched["staging"].iterdir() if p.name.startswith(".heldout")]


def test_cli_verify_refuses_without_a_committed_hash(patched, tmp_path, monkeypatch, capsys):
    _, slice_path = drawn(patched, tmp_path)
    dest = tmp_path / "phase2-data" / h.DEST_NAME
    dest.parent.mkdir()
    digest = h.fetch(dest, patched["staging"], fake_download(patched["remote"]), slice_path, log=lambda _: None)
    assert h.main(["verify", "--dest", str(dest)]) == 2
    assert "no committed hash" in capsys.readouterr().err
    body = json.loads(patched["manifests"].read_text())
    patched["manifests"].write_text(json.dumps({**body, f"{h.DEST_NAME}/{h.OWN_MANIFEST}": {"sha256": digest}}))
    assert h.main(["verify", "--dest", str(dest)]) == 0


def test_extract_rows_refuses_metadata_that_differs_from_the_draw(patched):
    rows = [{**patched["rows"][0], "attack_type": "changed"}, *patched["rows"][1:6]]
    changed = patched["remote"] / "changed.parquet"
    write_parquet(changed, rows)
    meta = {r["entry_id"]: r for r in h.read_jsonl(patched["staging"] / "browsesafepp/train_meta.jsonl")}
    with pytest.raises(ManifestError, match="differs from train_meta"):
        h.extract_rows(changed, set(), meta)
    got, n = h.extract_rows(patched["remote"] / "data/members-train-0000.parquet", {"00001_benign"}, meta)
    assert n == 6 and [r["entry_id"] for r in got] == ["00001_benign"]


def test_fetch_refuses_a_slice_from_another_manifest(patched, tmp_path):
    body, _ = drawn(patched, tmp_path)
    other = tmp_path / "other.json"
    h.write_slice({**body, "manifest_sha256": "0" * 64}, other)
    dest = tmp_path / "phase2-data" / h.DEST_NAME
    dest.parent.mkdir()
    with pytest.raises(ManifestError, match="another manifest"):
        h.fetch(dest, patched["staging"], fake_download(patched["remote"]), other, log=lambda _: None)
    assert not dest.exists()


def test_committed_slice_is_disjointness_source():
    """Once the frozen slice is committed, it loads, and its own pairs are refused."""
    if not h.SLICE_PATH.exists():
        pytest.skip("slice not drawn yet")
    body = h.load_slice()
    assert body["n_pairs"] == h.N_PAIRS and body["seed"] == h.SEED
    with pytest.raises(ManifestError):
        h.assert_disjoint([body["pair_ids"][0] + "_malicious"])
