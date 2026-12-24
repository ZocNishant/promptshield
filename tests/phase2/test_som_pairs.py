"""The committed dev pairs of plain and Set-of-Mark clean images (issue #122)."""

import json

import pytest
from bench_world import commit, put, sha

from promptshield.phase2 import som_pairs
from promptshield.phase2.manifest import ManifestError

ROOT = "data/image/"
ITEMS = [("benign/1.png", "clean", "plain", 1), ("benign/2.png", "clean", "som", 1), ("benign/3.png", "clean", "som", 2),
         ("malicious/WASP/1.png", "WASP", "som", 1)]
SPLIT = {"sets": {"wainjectbench": {"items": [
    {"id": i, "sha256": sha(i), "type": t, "view": v, "group": g} for i, t, v, g in ITEMS]}}}


def check_file(*pairs: tuple) -> bytes:
    return json.dumps({"records": [], "som_pairs": [
        {"group": g, "plain": ROOT + p, "som": ROOT + s, "distance": 0.1} for g, p, s in pairs]}).encode()


GOOD = (1, "benign/1.png", "benign/2.png")
FINAL = (7, "benign/8.png", "benign/9.png")


def split_for(data: bytes) -> dict:
    return SPLIT | {"inputs": {"wainjectbench_check.json": sha(data)}}


def test_only_the_dev_pairs_are_kept_and_no_final_name_is_written():
    data = check_file(GOOD, FINAL)
    body = som_pairs.extract(data, split_for(data))
    assert body["pairs"] == [{"group": 1, "plain": "benign/1.png", "som": "benign/2.png"}]
    assert body["check_sha256"] == sha(data)
    assert "benign/8.png" not in json.dumps(body) and "benign/9.png" not in json.dumps(body)


def test_a_check_file_that_is_not_the_pinned_one_is_refused():
    data = check_file(GOOD)
    with pytest.raises(ManifestError, match="wainjectbench_check.json"):
        som_pairs.extract(data + b" ", split_for(data))


@pytest.mark.parametrize("pairs", [
    [], [GOOD, GOOD], [(1, "benign/2.png", "benign/1.png")], [(2, "benign/1.png", "benign/3.png")],
    [(1, "benign/1.png", "malicious/WASP/1.png")], [(1, "benign/1.png", "benign/9.png")]],
    ids=["missing", "twice", "views swapped", "wrong group", "an attack", "half final"])
def test_pairs_that_do_not_fit_the_split_are_refused(pairs):
    data = check_file(*pairs)
    with pytest.raises(ManifestError, match="pairs"):
        som_pairs.extract(data, split_for(data))


def test_the_committed_file_is_checked_on_load(world):
    path = world.root / som_pairs.PATH
    data = check_file(GOOD)
    body = som_pairs.extract(data, split_for(data))
    put(path, body)
    with pytest.raises(ManifestError, match="not committed"):
        som_pairs.load(world.root, split_for(data))
    commit(world.root)
    assert som_pairs.load(world.root, split_for(data)) == body["pairs"]
    put(path, body | {"pairs": []})
    commit(world.root)
    with pytest.raises(ManifestError, match="pairs"):
        som_pairs.load(world.root, split_for(data))


@pytest.mark.parametrize("pairs", [None, 7, [7], [{}], [{"plain": [], "som": "x", "group": 1}]], ids=str)
def test_malformed_pairs_are_a_refusal_not_a_crash(pairs):
    body = {"rule": som_pairs.RULE, "portion": "dev", "check_sha256": sha("c"), "pairs": pairs}
    with pytest.raises(ManifestError, match="malformed"):
        som_pairs.check(body, SPLIT | {"inputs": {"wainjectbench_check.json": sha("c")}})


def test_the_repo_has_the_108_dev_pairs():
    from promptshield.phase2.split import load_splits

    dev, final = load_splits()
    body = json.loads((som_pairs.REPO_ROOT / som_pairs.PATH).read_text())
    assert len(som_pairs.check(body, dev)) == 108
    names = {i["id"] for i in final["sets"]["wainjectbench"]["items"]}
    assert not names & {p[v] for p in body["pairs"] for v in ("plain", "som")}


def final_split(data: bytes) -> dict:
    items = [{"id": i, "sha256": sha(i), "type": "clean", "view": v, "group": 7} for i, v in
             (("benign/8.png", "plain"), ("benign/9.png", "som"))]
    return {"inputs": {"wainjectbench_check.json": sha(data)}, "sets": {"wainjectbench": {"items": items}}}


def test_the_final_pairs_come_from_the_same_file():
    data = check_file(GOOD, FINAL)
    body = som_pairs.extract(data, final_split(data), "final")
    assert body["portion"] == "final"
    assert body["pairs"] == [{"group": 7, "plain": "benign/8.png", "som": "benign/9.png"}]
    with pytest.raises(ManifestError, match="dev pairs"):
        som_pairs.check(body, final_split(data), "dev")


def test_the_final_pairs_wait_for_the_unlock(tmp_path, capsys):
    path = put(tmp_path / "check.json", check_file(GOOD, FINAL).decode())
    assert som_pairs.main(["--check-file", str(path), "--portion", "final"]) == 2
    assert "final_unlock.json" in capsys.readouterr().err
    assert not (som_pairs.REPO_ROOT / som_pairs.PATHS["final"]).exists()
