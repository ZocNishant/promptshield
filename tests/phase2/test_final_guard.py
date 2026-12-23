"""Phase 2 follow-up 5: the final guard and the unlock binding (spec test 15)."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from promptshield.phase2 import final_guard as fg
from promptshield.phase2 import split as sp
from promptshield.phase2.manifest import ManifestError, sha256_file


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=root, check=True,
                          capture_output=True, text=True).stdout


def put(path: Path, body) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body if isinstance(body, str) else json.dumps(body), encoding="utf-8")
    return path


CLEAN = {"dev": ["dev1", "parked", "twin"], "final": ["final1", "parked", "twin", "twin", "twinf", "twinf"]}


def clean_pages(portion: str) -> list[tuple[str, str]]:
    """(screenshot, HTML) hashes. ``parked`` shares its screenshot across the portions; ``twin`` pages are identical."""
    return [(sha(s), sha(f"h{s}" if s.startswith("twin") else f"h{portion}{s}")) for s in CLEAN[portion]]


def clean_files(portion: str) -> dict[str, str]:
    """The portion's real-clean manifest files."""
    out = {"run.json": sha("run"), "records/a.json": sha("record")}
    for n, (shot, html) in enumerate(clean_pages(portion)):
        out |= {f"pages/{portion}{n}.example.png": shot, f"pages/{portion}{n}.example.html": html}
    return out


def split_body(portion: str) -> dict:
    bodies = {p: one_side(p) for p in ("dev", "final")}
    return bodies[portion] | {"inventory_sha256": sp.inventory_sha256(sp.inventory(*bodies.values()))}


def one_side(portion: str) -> dict:
    p = portion
    return {"name": f"phase2_{p}_v1", "portion": p, "rule": "r", "seed": 1, "heldout_types": ["EIA", "VWA-adv"],
            "inputs": {}, "sets": {
                "wainjectbench": {"items": [{"id": f"malicious/popup/{p}{n}.png", "sha256": sha(f"w{p}{n}"),
                                             "type": "Pop-up", "view": "som", "group": f"{p}{n}"} for n in range(3)]},
                "vpibench": {"images": 1, "cases": [{"id": f"case_{p}", "image_sha256": sha(f"v{p}"), "weight": "1",
                                                     "objective": f"o{p}", "group": p, "platform": "amazon"}],
                             "files": [{"path": f"pages/{p}.png", "sha256": sha(f"v{p}")},
                                       {"path": "cases.json", "sha256": sha(f"c{p}")}]},
                "real_clean": {"items": [{"id": i, "sha256": shot, "html_sha256": html} for i, (shot, html) in
                                         zip(sp.page_ids(p, clean_pages(p)), clean_pages(p), strict=True)],
                               **({"screenshots_also_in_dev": sorted([sha("parked"), sha("twin")]),
                                   "html_also_in_dev": [sha("htwin")]} if p == "final" else {})}}}


def write_manifest(path: Path, files: dict[str, str]) -> Path:
    entries = [{"path": p, "size": 1, "sha256": s, "git_blob": None} for p, s in sorted(files.items())]
    return put(path, {"n_files": len(entries), "files": entries})


def wain_files(portion: str) -> dict[str, str]:
    return {i["id"]: i["sha256"] for i in split_body(portion)["sets"]["wainjectbench"]["items"]}


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    """Built once: a checkout with a merged unlock, and the final WAInjectBench manifest outside it."""
    base = tmp_path_factory.mktemp("guard")
    build(base)
    return base


@pytest.fixture
def world(template, tmp_path):
    shutil.copytree(template, tmp_path, dirs_exist_ok=True)
    root = tmp_path / "repo"
    unlock = json.loads((root / fg.UNLOCK).read_text())
    return {"root": root, "row": unlock["rows"][0], "manifest": tmp_path / "final/wainjectbench/manifest.json",
            "thresholds": root / "configs/phase2/thresholds.json", "adapter": root / "configs/phase2/adapter.json",
            "unlock": unlock}


def build(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    for p, name in (("dev", sp.DEV_FILE), ("final", sp.FINAL_FILE)):
        put(root / "configs/splits" / name, split_body(p))
    thresholds = put(root / "configs/phase2/thresholds.json", {"t": 0.5})
    adapter = put(root / "configs/phase2/adapter.json", {"a": 1})
    put(root / "src/code.py", "x = 1\n")
    manifest = write_manifest(tmp_path / "final/wainjectbench/manifest.json", wain_files("final"))
    row = fg.make_row("ward", "rev1", sha("weights"), "native", adapter, thresholds)
    w = {"root": root, "unlock": {
        "rows": [row], "final_split_sha256": sha256_file(root / "configs/splits" / sp.FINAL_FILE),
        "final_manifests": {"wainjectbench": sha256_file(manifest), "vpibench": sha("v"), "real_clean": sha("r")}}}
    commit_unlock(w)


def commit_unlock(w: dict, quoted: str | None = None) -> None:
    path = put(w["root"] / fg.UNLOCK, w["unlock"])
    put(w["root"] / "DECISIONS.md", "# DECISIONS.md\n\n## 2026-12-23 — Other\n\n- `" + sha("other") + "`\n\n"
        f"## 2027-03-01 — Phase 2 final unlock\n\n- **Unlock file:** `{quoted or sha256_file(path)}`\n\n"
        f"## 2027-03-02 — Later\n\n- `{sha('later')}`\n")
    git(w["root"], "add", "-A")
    git(w["root"], "commit", "-q", "--allow-empty", "-m", "unlock")


def check(w: dict, **changes):
    args = {"row": w["row"], "set_name": "wainjectbench", "manifest_path": w["manifest"], "repo_root": w["root"]}
    return fg.check_final_run(**{**args, **changes})


def refused(w: dict, match: str, **changes) -> None:
    before = sorted(p for p in w["root"].rglob("*") if ".git" not in p.parts)
    with pytest.raises(fg.FinalGuardError, match=match):
        check(w, **changes)
    assert sorted(p for p in w["root"].rglob("*") if ".git" not in p.parts) == before  # nothing written


# --- without --final ---


def splits_of(w: dict) -> tuple[dict, dict]:
    return sp.load_splits(w["root"] / "configs/splits")


def test_dev_inputs_pass(world):
    dev, final = splits_of(world)
    fg.refuse_final(wain_files("dev").items(), dev, final)
    fg.refuse_final([("case_dev", None), ("pages/dev.png", sha("vdev")), ("cases.json", sha("cdev"))], dev, final)


@pytest.mark.parametrize("item", [
    ("malicious/popup/final0.png", None), ("renamed.png", sha("wfinal0")), ("case_final", None),
    ("pages/final.png", None), ("cases.json", sha("cfinal")), ("x.html", sha("hfinalfinal1")),
    ("x.html", sha("hfinalparked")), ("x.html", sha("htwinf")),
    (sp.page_ids("final", clean_pages("final"))[0], None), (sp.page_ids("final", clean_pages("final"))[3], None)])
def test_any_final_id_or_hash_is_refused_and_named(world, item):
    dev, final = splits_of(world)
    with pytest.raises(fg.FinalGuardError, match=item[0].replace(".", r"\.")):
        fg.refuse_final([*wain_files("dev").items(), item], dev, final)


def test_files_shared_with_a_dev_page_are_allowed_in_dev(world):
    dev, final = splits_of(world)
    fg.refuse_final([("a.png", sha("parked")), ("b.png", sha("twin")), ("b.html", sha("htwin"))], dev, final)


def test_the_dev_real_clean_manifest_passes_but_not_with_a_final_page_that_looks_like_a_dev_one(world, tmp_path):
    splits = world["root"] / "configs/splits"
    fg.check_dev_manifest("real_clean", write_manifest(tmp_path / "ok.json", clean_files("dev")), splits)
    twin = {"pages/z.example.png": sha("twin"), "pages/z.example.html": sha("htwin")}
    bad = write_manifest(tmp_path / "bad.json", clean_files("dev") | twin)  # a second copy: dev has only one
    with pytest.raises(fg.FinalGuardError, match="not dev pages"):
        fg.check_dev_manifest("real_clean", bad, splits)


@pytest.mark.parametrize("lost", [sha("wfinal1"), sha("hfinalfinal1")])
def test_a_final_row_dropped_from_the_split_does_not_disable_the_dev_guard(world, tmp_path, lost):
    path = world["root"] / "configs/splits" / sp.FINAL_FILE
    body = json.loads(path.read_text())
    for s in ("wainjectbench", "real_clean"):
        body["sets"][s]["items"] = [i for i in body["sets"][s]["items"] if lost not in i.values()]
    put(path, body)
    manifest = write_manifest(tmp_path / "dev.json", wain_files("dev") | {"a.png": lost})
    with pytest.raises(ManifestError, match="inventory"):
        fg.check_dev_manifest("wainjectbench", manifest, path.parent)


def test_dev_manifest_with_one_final_item_is_refused(world, tmp_path):
    good = write_manifest(tmp_path / "dev.json", wain_files("dev"))
    fg.check_dev_manifest("wainjectbench", good, world["root"] / "configs/splits")
    bad = write_manifest(tmp_path / "mixed.json", wain_files("dev") | {"a.png": sha("wfinal1")})
    with pytest.raises(fg.FinalGuardError, match=r"a\.png"):
        fg.check_dev_manifest("wainjectbench", bad, world["root"] / "configs/splits")


def test_a_final_file_in_a_working_folder_is_refused_by_its_bytes(world, tmp_path):
    dev, final = splits_of(world)
    stray = put(tmp_path / "work/innocent.png", "wfinal2")
    with pytest.raises(fg.FinalGuardError, match="innocent"):
        fg.refuse_final_files([stray], dev, final)


def test_the_guard_error_is_a_refused_input():
    assert issubclass(fg.FinalGuardError, ManifestError)  # the CLIs turn it into exit 2


# --- with --final ---


def test_a_listed_row_on_a_clean_checkout_passes(world):
    folder = check(world)
    assert folder == check(world)
    assert folder.is_relative_to(world["root"] / fg.FINAL_RESULTS) and not folder.exists()


def test_dirty_tree_is_refused(world):
    (world["root"] / "src/code.py").write_text("x = 2\n")
    refused(world, "uncommitted")


@pytest.mark.parametrize("name", ["src/new.py", "configs/phase2/new.json"])
def test_untracked_code_or_config_is_refused_but_results_are_not(world, name):
    put(world["root"] / "results/other.json", {})
    check(world)
    put(world["root"] / name, "")
    refused(world, "untracked")


def test_unlock_missing_at_head_is_refused_even_if_another_commit_has_it(world):
    git(world["root"], "rm", "-q", fg.UNLOCK)
    git(world["root"], "commit", "-q", "-m", "no unlock")
    refused(world, "not committed at HEAD")


def test_decisions_quoting_another_hash_is_refused(world):
    commit_unlock(world, quoted=sha("wrong"))
    refused(world, "DECISIONS")


@pytest.mark.parametrize("text", ["# none\n", "## 2027-03-01 — Phase 2 final unlock\n\nno hash\n",
                                  "## 2027-03-01 — Phase 2 final unlock\n" + "a" * 64 + "\n## 2027-03-02 — Phase 2 "
                                  "final unlock\n" + "a" * 64 + "\n"])
def test_decisions_without_exactly_one_unlock_entry_and_hash_is_refused(world, text):
    put(world["root"] / "DECISIONS.md", text)
    git(world["root"], "commit", "-qam", "x")
    refused(world, "DECISIONS")


def test_changed_thresholds_or_adapter_file_is_refused(world, tmp_path):
    for field in ("adapter", "thresholds"):
        files = {"adapter": world["adapter"], "thresholds": world["thresholds"]}
        files[field] = put(tmp_path / f"{field}.json", {"changed": 1})
        row = fg.make_row("ward", "rev1", sha("weights"), "native", **files)
        refused(world, f"{field}.*sha256", row=row)


@pytest.mark.parametrize(("field", "value"), [("model_revision", "rev2"), ("weights_sha256", sha("other")),
                                              ("input_mode", "screenshot"), ("baseline", "snapguard")])
def test_a_changed_or_unlisted_row_is_refused(world, field, value):
    refused(world, field if field != "baseline" else "not listed", row={**world["row"], field: value})


def test_the_split_file_must_be_the_unlocked_one(world):
    world["unlock"]["final_split_sha256"] = sha("another split")
    commit_unlock(world)
    refused(world, "split file")


@pytest.mark.parametrize("change", ["mixed", "subset", "superset"])
def test_a_manifest_that_is_not_exactly_final_is_refused(world, tmp_path, change):
    files = wain_files("final")
    if change == "mixed":
        files |= dict([next(iter(wain_files("dev").items()))])
    elif change == "subset":
        files.popitem()
    else:
        files["extra.png"] = sha("extra")
    other = write_manifest(tmp_path / "other.json", files)
    refused(world, "manifest", manifest_path=other)  # its hash is not the unlocked one
    world["unlock"]["final_manifests"]["wainjectbench"] = sha256_file(other)
    commit_unlock(world)
    refused(world, "dev item" if change == "mixed" else "exactly the final items", manifest_path=other)


def unlock_real_clean(w: dict, path: Path, files: dict[str, str]) -> dict:
    """Commit an unlock that names this real-clean manifest, and return the arguments that use it."""
    manifest = write_manifest(path, files)
    w["unlock"]["final_manifests"]["real_clean"] = sha256_file(manifest)
    commit_unlock(w)
    return {"set_name": "real_clean", "manifest_path": manifest}


def test_real_clean_final_manifest_with_identical_pages_passes(world, tmp_path):
    files = clean_files("final") | {"sites_final.csv": sha("list"), "assignment_final.csv": sha("plan")}
    check(world, **unlock_real_clean(world, tmp_path / "rc.json", files))


@pytest.mark.parametrize(("change", "match"), [
    ({"pages/final1.example.html": sha("hdevparked")}, "exactly the final items"),  # a dev page in place of a final one
    ({"pages/z.example.png": sha("final1"), "pages/z.example.html": sha("hfinalfinal1")}, "exactly the final items"),
    ({"pages/z.example.png": sha("twin"), "pages/z.example.html": sha("htwin")}, "exactly the final items"),
    ({"pages/z.example.html": sha("x")}, "without its pair"), ({"pages/z.example.png": sha("x")}, "without its pair"),
    ({"pages/z.txt": sha("x")}, "unexpected file"), ({"more/z.png": sha("x")}, "unexpected file"),
    ({"pages/final3.example.png": None, "pages/final3.example.html": None}, "exactly the final items")],
    ids=["dev-page", "copied-page", "third-twin", "html-only", "png-only", "other-type", "other-folder", "lost-twin"])
def test_real_clean_final_manifest_that_is_not_exact_is_refused(world, tmp_path, change, match):
    files = {k: v for k, v in (clean_files("final") | change).items() if v}
    refused(world, match, **unlock_real_clean(world, tmp_path / "rc.json", files))


def test_membership_comes_from_the_committed_split_not_the_checked_out_one(world, tmp_path):
    root, name = world["root"], f"configs/splits/{sp.FINAL_FILE}"
    path = root / name
    body = json.loads(path.read_text())
    dropped = body["sets"]["wainjectbench"]["items"].pop()
    both = [one_side("dev"), {**body, "sets": body["sets"]}]
    digest = sp.inventory_sha256(sp.inventory(*both))
    for side, side_body in zip((sp.DEV_FILE, sp.FINAL_FILE), both, strict=True):  # a consistent split, other bytes
        git(root, "update-index", "--assume-unchanged", f"configs/splits/{side}")
        put(root / "configs/splits" / side, side_body | {"inventory_sha256": digest})
    assert not git(root, "status", "--porcelain")  # git reports a clean tree
    check(world)  # the committed split has every item of the manifest
    files = wain_files("final")
    del files[dropped["id"]]
    short = write_manifest(tmp_path / "short.json", files)
    unlock = json.loads((root / fg.UNLOCK).read_text())
    unlock["final_manifests"]["wainjectbench"] = sha256_file(short)
    world["unlock"] = unlock
    commit_unlock(world)
    refused(world, "exactly the final items", manifest_path=short)


def test_a_checkout_with_converted_line_endings_still_uses_the_committed_split(world):
    root = world["root"]
    put(root / ".gitattributes", "configs/splits/*.json text eol=crlf\n")
    for name in (sp.DEV_FILE, sp.FINAL_FILE):
        path = root / "configs/splits" / name
        path.write_bytes(sp.json_bytes(json.loads(path.read_text())))
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "attributes")
    blob = subprocess.run(["git", "show", f"HEAD:configs/splits/{sp.FINAL_FILE}"], cwd=root, capture_output=True,
                          check=True).stdout
    world["unlock"]["final_split_sha256"] = hashlib.sha256(blob).hexdigest()
    commit_unlock(world)
    for name in (sp.DEV_FILE, sp.FINAL_FILE):
        (root / "configs/splits" / name).unlink()
        git(root, "checkout", "--", f"configs/splits/{name}")
        assert b"\r\n" in (root / "configs/splits" / name).read_bytes()
    assert not git(root, "status", "--porcelain") and b"\r" not in blob
    check(world)


def test_a_second_final_run_is_refused_and_an_unfinished_one_may_resume(world):
    folder = check(world)
    put(folder / "run.json", {})
    assert check(world) == folder
    put(folder / "manifest.json", {})
    with pytest.raises(fg.FinalGuardError, match="one shot"):
        check(world)


@pytest.mark.parametrize("change", [{"rows": []}, {"extra": 1}, {"final_manifests": {"wainjectbench": "x"}}])
def test_a_malformed_unlock_file_is_refused(world, change):
    world["unlock"] |= change
    commit_unlock(world)
    refused(world, "final_unlock.json")


def test_unknown_set_is_refused(world):
    refused(world, "unknown set", set_name="browsesafepp")
