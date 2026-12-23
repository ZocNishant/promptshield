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


def split_body(portion: str) -> dict:
    p = portion
    return {"name": f"phase2_{p}_v1", "portion": p, "rule": "r", "seed": 1, "heldout_types": ["EIA", "VWA-adv"],
            "inputs": {}, "sets": {
                "wainjectbench": {"items": [{"id": f"malicious/popup/{p}{n}.png", "sha256": sha(f"w{p}{n}"),
                                             "type": "Pop-up", "view": "som", "group": f"{p}{n}"} for n in range(3)]},
                "vpibench": {"images": 1, "cases": [{"id": f"case_{p}", "image_sha256": sha(f"v{p}"), "weight": "1",
                                                     "objective": f"o{p}", "group": p, "platform": "amazon"}],
                             "files": [{"path": f"pages/{p}.png", "sha256": sha(f"v{p}")},
                                       {"path": "cases.json", "sha256": sha(f"c{p}")}]},
                "real_clean": {"items": [{"id": sp.page_id(sha(s), sha(f"h{p}{s}")), "sha256": sha(s),
                                          "html_sha256": sha(f"h{p}{s}")} for s in (f"{p}1", "parked")],
                               **({"screenshots_also_in_dev": [sha("parked")]} if p == "final" else {})}}}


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
    ("x.html", sha("hfinalparked")), (sp.page_id(sha("final1"), sha("hfinalfinal1")), None)])
def test_any_final_id_or_hash_is_refused_and_named(world, item):
    dev, final = splits_of(world)
    with pytest.raises(fg.FinalGuardError, match=item[0].replace(".", r"\.")):
        fg.refuse_final([*wain_files("dev").items(), item], dev, final)


def test_a_screenshot_shared_with_a_dev_page_is_allowed_in_dev(world):
    dev, final = splits_of(world)
    fg.refuse_final([("pages/parked.png", sha("parked"))], dev, final)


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


def test_real_clean_final_manifest_is_matched_page_by_page(world, tmp_path):
    pages = {f"pages/{s}.example.png": sha(s) for s in ("final1", "parked")}
    pages |= {f"pages/{s}.example.html": sha(f"hfinal{s}") for s in ("final1", "parked")}
    for files, ok in ((pages | {"sites_final.csv": sha("list")}, True),
                      (pages | {"pages/parked.example.html": sha("hdevparked")}, False)):
        manifest = write_manifest(tmp_path / f"rc{ok}.json", files)
        world["unlock"]["final_manifests"]["real_clean"] = sha256_file(manifest)
        commit_unlock(world)
        if ok:
            check(world, set_name="real_clean", manifest_path=manifest)
        else:
            refused(world, "dev item", set_name="real_clean", manifest_path=manifest)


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
