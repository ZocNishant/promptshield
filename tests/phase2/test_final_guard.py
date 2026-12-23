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


CLEAN_FOLDER = "configs/phase2/real_clean"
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


def sites_csv() -> str:
    """The repo's list: the kept dev pages under the names ``clean_files`` gives them, and one dropped final page."""
    rows = [f"dev{n}.example,dev,kept,{shot},{html}" for n, (shot, html) in enumerate(clean_pages("dev"))]
    return "\n".join(["domain,portion,status,screenshot_sha256,html_sha256", *rows, "gone.example,final,timeout,,", ""])


def capture_body() -> dict:
    """``capture.json``; the two manifest hashes are filled in by ``pin``."""
    return {"sites_csv_sha256": sha(sites_csv()), "sites_final_csv_sha256": sha("list"),
            "assignment_final_sha256": sha("plan"), "dev_manifest_sha256": sha("no"), "final_manifest_sha256": sha("no")}


def pin(root: Path, portion: str, manifest: Path) -> None:
    path = root / CLEAN_FOLDER / "capture.json"
    put(path, json.loads(path.read_text()) | {f"{portion}_manifest_sha256": sha256_file(manifest)})


def split_body(portion: str) -> dict:
    bodies = {p: one_side(p) for p in ("dev", "final")}
    return bodies[portion] | {"inventory_sha256": sp.inventory_sha256(sp.inventory(*bodies.values()))}


def one_side(portion: str) -> dict:
    p = portion
    return {"name": f"phase2_{p}_v1", "portion": p, "rule": "r", "seed": 1, "heldout_types": ["EIA", "VWA-adv"],
            "inputs": {"real_clean/sites.csv": sha(sites_csv()), "real_clean/sites_final.csv": sha("list")}, "sets": {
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


def vpi_files(portion: str) -> dict[str, str]:
    return {f["path"]: f["sha256"] for f in split_body(portion)["sets"]["vpibench"]["files"]}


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
    put(root / CLEAN_FOLDER / "sites.csv", sites_csv())
    put(root / CLEAN_FOLDER / "capture.json", capture_body())
    pin(root, "dev", write_manifest(tmp_path / "dev/real_clean/manifest.json", clean_files("dev")))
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


def splits_of(w: dict) -> tuple[dict, dict, dict]:
    """What ``refuse_final`` needs: both splits and the capture record."""
    dev, final = sp.load_splits(w["root"] / "configs/splits")
    return dev, final, fg.read_capture(w["root"] / CLEAN_FOLDER, final)


def check_dev(w: dict, set_name: str, manifest: Path, **kw) -> None:
    fg.check_dev_manifest(set_name, manifest, w["root"] / "configs/splits", w["root"] / CLEAN_FOLDER, **kw)


def test_dev_inputs_pass(world):
    known = splits_of(world)
    fg.refuse_final(wain_files("dev").items(), *known)
    fg.refuse_final([("case_dev", None), ("pages/dev.png", sha("vdev")), ("cases.json", sha("cdev"))], *known)


@pytest.mark.parametrize("item", [
    ("malicious/popup/final0.png", None), ("renamed.png", sha("wfinal0")), ("case_final", None),
    ("pages/final.png", None), ("cases.json", sha("cfinal")), ("x.html", sha("hfinalfinal1")),
    ("x.html", sha("hfinalparked")), ("x.html", sha("htwinf")),
    (sp.page_ids("final", clean_pages("final"))[0], None), (sp.page_ids("final", clean_pages("final"))[3], None),
    ("sites_final.csv", None), ("a/assignment_final.csv", None), ("x.csv", sha("list")), ("x.csv", sha("plan"))])
def test_any_final_id_or_hash_is_refused_and_named(world, item):
    with pytest.raises(fg.FinalGuardError, match=item[0].replace(".", r"\.")):
        fg.refuse_final([*wain_files("dev").items(), item], *splits_of(world))


def test_files_shared_with_a_dev_page_are_allowed_in_dev(world):
    fg.refuse_final([("a.png", sha("parked")), ("b.png", sha("twin")), ("b.html", sha("htwin"))], *splits_of(world))


def test_the_captured_dev_real_clean_manifest_passes(world, tmp_path):
    check_dev(world, "real_clean", write_manifest(tmp_path / "ok.json", clean_files("dev")))


def page(name: str, content: str | None) -> dict:
    """A page's two manifest entries; ``None`` takes the page out."""
    return {f"pages/{name}.example.png": content and sha(content),
            f"pages/{name}.example.html": content and sha(f"h{content}")}


def dev_pages() -> dict[str, str]:
    return {k: v for k, v in clean_files("dev").items() if k.startswith("pages/")}


CHANGES = {"substituted domain": page("dev2", None) | page("z", "twin"),  # dev2 is the twin page: the count stays equal
           "extra copy": page("z", "twin"),
           "swapped names": page("dev0", "twin") | {"pages/dev2.example.png": sha("dev1"),
                                                     "pages/dev2.example.html": sha("hdevdev1")},
           "other html": {"pages/dev1.example.html": sha("htwin")}}


@pytest.mark.parametrize("change", CHANGES.values(), ids=CHANGES)
def test_a_dev_real_clean_page_must_have_its_own_domain_and_both_hashes(world, tmp_path, change):
    def changed(files: dict) -> dict:
        return {k: v for k, v in (files | change).items() if v}

    full = write_manifest(tmp_path / "full.json", changed(clean_files("dev")))
    with pytest.raises(fg.FinalGuardError, match="dev_manifest_sha256"):
        check_dev(world, "real_clean", full)
    with pytest.raises(fg.FinalGuardError, match="not kept dev pages"):
        check_dev(world, "real_clean", write_manifest(tmp_path / "sub.json", changed(dev_pages())), subset=True)


def test_a_missing_dev_page_is_refused_unless_the_manifest_is_a_declared_subset(world, tmp_path):
    files = {k: v for k, v in dev_pages().items() if "dev2" not in k}  # the page that final has twice
    lists = {k: v for k, v in clean_files("dev").items() if k not in dev_pages()}
    with pytest.raises(fg.FinalGuardError, match="dev_manifest_sha256"):
        check_dev(world, "real_clean", write_manifest(tmp_path / "full.json", files | lists))
    check_dev(world, "real_clean", write_manifest(tmp_path / "sub.json", files), subset=True)


@pytest.mark.parametrize("name", ["run.json", "records/dev0.example.json"])
def test_a_subset_holds_pages_only_because_nothing_pins_its_other_files(world, tmp_path, name):
    bad = write_manifest(tmp_path / "sub.json", dev_pages() | {name: sha("x")})
    with pytest.raises(fg.FinalGuardError, match="unexpected file"):
        check_dev(world, "real_clean", bad, subset=True)


FINAL_LISTS = [("sites_final.csv", "x"), ("assignment_final.csv", "x"), ("sites_final.csv", "list"),
               ("assignment_final.csv", "plan"), ("run.json", "list"), ("records/z.json", "plan"), ("notes.csv", "list")]


@pytest.mark.parametrize("subset", [False, True])
@pytest.mark.parametrize(("name", "content"), FINAL_LISTS)
@pytest.mark.parametrize("set_name", fg.SETS)
def test_the_final_lists_are_refused_in_every_dev_manifest_also_renamed(world, tmp_path, set_name, name, content, subset):
    files = {"real_clean": clean_files("dev"), "wainjectbench": wain_files("dev"), "vpibench": vpi_files("dev")}[set_name]
    bad = write_manifest(tmp_path / "bad.json", files | {name: sha(content)})
    pin(world["root"], "dev", bad)  # refused for its content, not only because its hash is not the pinned one
    with pytest.raises(fg.FinalGuardError, match="final items without --final.*" + name.replace(".", r"\.")):
        check_dev(world, set_name, bad, subset=subset)


def test_a_loose_final_list_is_refused_by_its_bytes(world, tmp_path):
    with pytest.raises(fg.FinalGuardError, match="innocent"):
        fg.refuse_final_files([put(tmp_path / "innocent.txt", "plan")], *splits_of(world))


@pytest.mark.parametrize("set_name", ["wainjectbench", "vpibench"])
def test_a_benchmark_dev_manifest_holds_exactly_the_dev_files(world, tmp_path, set_name):
    files = wain_files("dev") if set_name == "wainjectbench" else vpi_files("dev")
    check_dev(world, set_name, write_manifest(tmp_path / "ok.json", files))
    for n, change in enumerate(({"new.png": sha("neither side")}, {min(files): sha("re-encoded")})):
        bad = write_manifest(tmp_path / f"bad{n}.json", files | change)
        for subset in (False, True):
            with pytest.raises(fg.FinalGuardError, match="not dev files"):
                check_dev(world, set_name, bad, subset=subset)
    fewer = write_manifest(tmp_path / "fewer.json", dict(list(files.items())[1:]))
    check_dev(world, set_name, fewer, subset=True)
    with pytest.raises(fg.FinalGuardError, match="missing"):
        check_dev(world, set_name, fewer)


def test_a_capture_record_or_site_list_of_another_capture_is_refused(world, tmp_path):
    good, folder = write_manifest(tmp_path / "ok.json", dev_pages()), world["root"] / CLEAN_FOLDER
    put(folder / "sites.csv", sites_csv() + "z.example,dev,kept,a,b\n")
    with pytest.raises(ManifestError, match=r"sites\.csv"):
        check_dev(world, "real_clean", good, subset=True)
    put(folder / "capture.json", capture_body() | {"sites_final_csv_sha256": sha("other")})
    with pytest.raises(fg.FinalGuardError, match=r"capture\.json"):
        check_dev(world, "wainjectbench", write_manifest(tmp_path / "w.json", wain_files("dev")))


@pytest.mark.parametrize("lost", [sha("wfinal1"), sha("hfinalfinal1")])
def test_a_final_row_dropped_from_the_split_does_not_disable_the_dev_guard(world, tmp_path, lost):
    path = world["root"] / "configs/splits" / sp.FINAL_FILE
    body = json.loads(path.read_text())
    for s in ("wainjectbench", "real_clean"):
        body["sets"][s]["items"] = [i for i in body["sets"][s]["items"] if lost not in i.values()]
    put(path, body)
    manifest = write_manifest(tmp_path / "dev.json", wain_files("dev") | {"a.png": lost})
    with pytest.raises(ManifestError, match="inventory"):
        check_dev(world, "wainjectbench", manifest)


def test_dev_manifest_with_one_final_item_is_refused(world, tmp_path):
    good = write_manifest(tmp_path / "dev.json", wain_files("dev"))
    check_dev(world, "wainjectbench", good)
    bad = write_manifest(tmp_path / "mixed.json", wain_files("dev") | {"a.png": sha("wfinal1")})
    with pytest.raises(fg.FinalGuardError, match=r"a\.png"):
        check_dev(world, "wainjectbench", bad)


def test_a_final_file_in_a_working_folder_is_refused_by_its_bytes(world, tmp_path):
    stray = put(tmp_path / "work/innocent.png", "wfinal2")
    with pytest.raises(fg.FinalGuardError, match="innocent"):
        fg.refuse_final_files([stray], *splits_of(world))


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


def unlock_real_clean(w: dict, path: Path, files: dict[str, str], captured: bool = True) -> dict:
    """Commit an unlock that names this real-clean manifest, and return the arguments that use it. ``captured``:
    ``capture.json`` names it too, so only its content can be wrong."""
    manifest = write_manifest(path, files)
    if captured:
        pin(w["root"], "final", manifest)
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


def test_a_final_manifest_with_a_substituted_domain_is_refused_even_if_the_unlock_names_it(world, tmp_path):
    files = clean_files("final")
    pin(world["root"], "final", write_manifest(tmp_path / "captured.json", files))
    files |= {f"pages/z.example.{k}": files.pop(f"pages/final2.example.{k}") for k in ("png", "html")}
    refused(world, "final_manifest_sha256", **unlock_real_clean(world, tmp_path / "rc.json", files, captured=False))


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
