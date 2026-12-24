"""Phase 2 follow-up 7b: the blind review sheet, its verdicts, escalation and the final summary (issue #123; spec tests
8 and 16, and the workflow half of 18)."""

import csv
import io
import json
import re
import shutil

import bench_world
import pytest
from bench_world import World, build, clean_page, commit, data_root, git, put, reseal, sha
from PIL import Image

from promptshield.bench import metrics, portion, review, summary
from promptshield.bench.__main__ import main
from promptshield.phase2 import final_guard as fg
from promptshield.phase2 import som_pairs
from promptshield.phase2.manifest import ManifestError, sha256_file

MODE, NATIVE = "screenshot-only", "native"
WAIN = {"dev": {"malicious/Pop-up/made-up-1.png": (200, 0), "malicious/WebInject/made-up-1.png": (220, 0),
                "benign/screenshot/made-up-1.png": (5, 0), "benign/screenshot/made-up-2.png": (230, 0)},
        "final": {"malicious/EIA/made-up-1.png": (210, 1), "malicious/EIA/made-up-2.png": (10, 1), "malicious/VWA-adv/made-up-1.png": (220, 1),
                  "malicious/Pop-up/made-up-9.png": (205, 1), "malicious/WebInject/made-up-9.png": (230, 1),
                  "benign/screenshot/made-up-8.png": (5, 1), "benign/screenshot/made-up-9.png": (6, 1)}}
PLAIN = {"malicious/WebInject/made-up-1.png", "benign/screenshot/made-up-1.png", "malicious/WebInject/made-up-9.png", "benign/screenshot/made-up-8.png"}
GROUPS = {"benign/screenshot/made-up-1.png": 1, "benign/screenshot/made-up-2.png": 1, "benign/screenshot/made-up-8.png": 2,
          "benign/screenshot/made-up-9.png": 2}
FLAGGED = {"dev": (201, 202, 203, 204), "final": (211, 212, 213, 214)}
CLEAN = {p: {f"{p}{red}.example": red for red in (*range(low, low + 8), *FLAGGED[p])}
         for p, low in (("dev", 11), ("final", 21))}
CLEAN["final"]["copy.example"] = 213  # the same page as another flagged one
# Seed 6: of the two copies of page 213, exactly one is among the first two flags on final
SETTINGS = {"seed": 6, "full_review_percent": 3, "sample": 60, "extra_percent": 20,
            "minimum_extra": {"dev": 2, "final": 2}}
REVIEW = "configs/phase2/review"


# --- which pages ---


def ids(n: int) -> list[str]:
    return [f"p{i}" for i in range(n)]


def plan(n: int, flags: dict, sheets=(), portion_="dev", set_name="real_clean", escalates=lambda row, verdicts: False,
         copies=None, **settings):
    base = SETTINGS | {"minimum_extra": {"dev": 150, "final": 300}} | settings
    return review.plan(portion_, {set_name: ids(n)}, {set_name: {r: set(f) for r, f in flags.items()}},
                       [{set_name: s} for s in sheets], base, escalates, {set_name: copies or {}})


@pytest.mark.parametrize("n,flags,selected", [(1000, 30, 30), (1000, 31, 31), (1000, 200, 60), (272, 8, 8), (272, 9, 9),
                                              (2000, 60, 60), (2000, 61, 60), (272, 100, 60), (1000, 0, 0)])
def test_the_cap(n, flags, selected):
    assert len(plan(n, {"a": ids(flags)}).selected["real_clean"]["a"]) == selected


@pytest.mark.parametrize("n,flags,full", [(1000, 30, True), (1000, 31, False), (272, 8, True), (272, 9, False)])
def test_a_row_above_three_percent_is_a_sampled_row(n, flags, full):
    got = plan(n, {"a": ids(flags)}, sample=5).selected["real_clean"]["a"]
    assert len(got) == (flags if full else 5)


@pytest.mark.parametrize("portion_,flags,extra", [("dev", 40, 150), ("final", 60, 300), ("dev", 0, 0)])
def test_the_unflagged_extra_has_a_minimum(portion_, flags, extra):
    got = plan(2000, {"a": ids(flags)}, portion_=portion_).extra["real_clean"]
    assert len(got) == extra and not set(got) & set(ids(flags))


def test_the_unflagged_extra_is_twenty_percent_rounded_up_or_all_there_is():
    many = {f"row{r}": ids(1000)[r * 60:(r + 1) * 60] for r in range(13)}  # 780 flagged pages on the sheet
    assert len(plan(1000, many).extra["real_clean"]) == 156
    assert len(plan(272, {"a": ids(9)}, set_name="wainjectbench").extra["wainjectbench"]) == 2  # no minimum there
    assert len(plan(100, {"a": ids(40)}).extra["real_clean"]) == 60


def test_a_new_row_leaves_the_other_samples_unchanged():
    one = plan(1000, {"a": ids(200)}).selected["real_clean"]["a"]
    two = plan(1000, {"a": ids(200), "b": ids(300)}).selected["real_clean"]
    assert two["a"] == one
    assert len(set(two["a"]) | set(two["b"])) < 120  # the shared order makes the samples overlap


def test_only_pages_without_a_verdict_go_on_the_next_sheet():
    first = plan(1000, {"a": ids(10)})
    seen = dict.fromkeys([*first.todo["real_clean"], *first.extra["real_clean"]], "clean")
    assert not any(plan(1000, {"a": ids(10)}, [seen]).todo.values())
    again = plan(1000, {"a": ids(10), "b": ids(20)}, [seen])
    assert again.todo["real_clean"] == set(ids(20)) - set(seen)
    # the minimum is already reached, so only the 20% are added
    assert 0 < len(again.extra["real_clean"]) <= 150 and not set(again.extra["real_clean"]) & set(seen)


def test_escalation_waits_for_the_first_sheet_and_then_takes_every_flag():
    def escalates(row, verdicts):
        return row == "a" and len(verdicts) < 100

    flags = {"a": ids(200), "b": ids(300)}
    first = plan(2000, flags, portion_="final", escalates=escalates)
    assert not first.escalated and len(first.todo["real_clean"]) < 120
    seen = dict.fromkeys([*first.todo["real_clean"], *first.extra["real_clean"]], "clean")
    second = plan(2000, flags, [seen], portion_="final", escalates=lambda row, v: row == "a" and set(ids(200)) - set(v))
    assert second.escalated == {"a"} and second.todo["real_clean"] == set(ids(200)) - set(seen)
    rest = dict.fromkeys([*second.todo["real_clean"], *second.extra["real_clean"]], "clean")
    done = plan(2000, flags, [seen, rest], portion_="final",
                escalates=lambda row, v: row == "a" and set(ids(200)) - set(v))
    assert done.escalated == {"a"} and not done.todo["real_clean"]


def whole(got, set_name: str = "real_clean") -> dict:
    return dict.fromkeys([*got.todo[set_name], *got.extra[set_name]], "clean")


def test_a_final_sheet_that_lost_its_unflagged_extra_is_refused():
    given = {"portion_": "final", "set_name": "wainjectbench"}
    first = plan(407, {"a": ["p7"]}, **given)
    assert len(whole(first, "wainjectbench")) == 2
    assert not any(plan(407, {"a": ["p7"]}, [whole(first, "wainjectbench")], **given).missing.values())
    with pytest.raises(ManifestError, match=r"final-1\.csv.*1 .*missing"):
        plan(407, {"a": ["p7"]}, [{"p7": "clean"}], **given)


@pytest.mark.parametrize("change,match", [
    (lambda s, extra, never: s.pop(extra), "1 missing"),
    (lambda s, extra, never: s.update(dict.fromkeys(never[:2], "clean")), "2 not on")])
@pytest.mark.parametrize("sheet", [1, 2])
def test_every_final_sheet_is_replayed_before_a_row_escalates(sheet, change, match):
    flags, asked = {"a": ids(200)}, []

    def escalates(row, verdicts):
        asked.append(len(verdicts))
        return bool(set(ids(200)) - set(verdicts))

    given = {"portion_": "final", "escalates": escalates}
    sheets = [whole(plan(2000, flags, **given))]
    sheets.append(whole(plan(2000, flags, sheets, **given)))
    assert not plan(2000, flags, sheets, **given).missing
    unflagged = next(i for i in sheets[sheet - 1] if int(i[1:]) >= 200)
    never = [i for i in ids(2000) if not any(i in s for s in sheets)]
    change(sheets[sheet - 1], unflagged, never)
    asked.clear()
    with pytest.raises(ManifestError, match=rf"final-{sheet}\.csv.*{match}"):
        plan(2000, flags, sheets, **given)
    assert len(asked) == sheet - 1  # the broken sheet itself never decides an escalation


def test_the_replay_expects_the_identical_copies_too():
    given = {"portion_": "final", "copies": {"p3": ["p3", "p90"], "p90": ["p3", "p90"]}}
    first = whole(plan(100, {"a": ["p3"]}, minimum_extra={"dev": 1, "final": 1}, **given))
    assert "p90" not in first
    given["minimum_extra"] = {"dev": 1, "final": 1}
    assert not plan(100, {"a": ["p3"]}, [first | {"p90": "clean"}], **given).missing
    with pytest.raises(ManifestError, match="1 missing"):
        plan(100, {"a": ["p3"]}, [first], **given)


def test_dev_never_escalates():
    got = plan(1000, {"a": ids(200)}, [dict.fromkeys(ids(1000), "clean")], escalates=lambda *a: True)
    assert not got.escalated


def test_the_repo_settings_are_the_specs():
    root = portion.fg.REPO_ROOT
    body = review.check_settings(json.loads((root / review.CONFIG).read_text()))
    assert {k: v for k, v in body.items() if k != "seed"} == {
        "full_review_percent": 3, "sample": 60, "extra_percent": 20, "minimum_extra": {"dev": 150, "final": 300}}


@pytest.mark.parametrize("change", [{"sample": 0}, {"sample": -1}, {"extra_percent": 1.5}, {"seed": -1}, {"sample": True},
                                    {"minimum_extra": {"dev": 150}}, {"other": 1}], ids=str)
def test_unusable_settings_are_refused(change):
    with pytest.raises(ManifestError, match="review.json"):
        review.check_settings(SETTINGS | change)


# --- the world ---


def pairs(p: str, plain: int, som: int, group: int) -> dict:
    return {"rule": som_pairs.RULE, "portion": p, "check_sha256": sha("check"), "pairs": [
        {"group": group, "plain": f"benign/screenshot/made-up-{plain}.png", "som": f"benign/screenshot/made-up-{som}.png"}]}


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    """Both rows calibrated and evaluated on dev; a sample of 2 pages."""
    base = tmp_path_factory.mktemp("review")
    with pytest.MonkeyPatch.context() as patch:
        for name, value in (("WAIN", WAIN), ("PLAIN", PLAIN), ("GROUPS", GROUPS), ("CLEAN", CLEAN), ("LANGUAGES", {})):
            patch.setattr(bench_world, name, value)
        build(base)
        put(base / "repo" / review.CONFIG, SETTINGS | {"sample": 2})
        put(base / "repo" / som_pairs.PATHS["dev"], pairs("dev", 1, 2, 1))
        commit(base / "repo")
        world = World(base, patch)
        world.calibrated(NATIVE, MODE)
        for mode, sets in ((NATIVE, ("real_clean", "vpibench")), (MODE, fg.SETS)):
            for name in sets:
                world.score("evaluate", name, mode)
        commit(world.root)
    return base


@pytest.fixture(scope="module")
def final_template(template, tmp_path_factory):
    """The same world after the unlock and every final run."""
    base = tmp_path_factory.mktemp("final")
    shutil.copytree(template, base, dirs_exist_ok=True)
    with pytest.MonkeyPatch.context() as patch:
        world = World(base, patch)
        world.unlock(NATIVE, MODE)
        shutil.copy(base / "final/real_clean/sites_final.csv", world.root / summary.SITES["final"])
        put(world.root / som_pairs.PATHS["final"], pairs("final", 8, 9, 2))
        commit(world.root)
        for mode, sets in ((NATIVE, ("real_clean", "vpibench")), (MODE, fg.SETS)):
            for name in sets:
                world.score("final", name, mode)
        commit(world.root)
    return base


@pytest.fixture
def world(template, tmp_path, monkeypatch):
    shutil.copytree(template, tmp_path, dirs_exist_ok=True)
    return World(tmp_path, monkeypatch)


@pytest.fixture
def final(final_template, tmp_path, monkeypatch):
    shutil.copytree(final_template, tmp_path, dirs_exist_ok=True)
    monkeypatch.setattr(metrics, "MAX_FPR", 0.4)  # 0 of 10 passes (25.9%), 2 of 10 does not (50.7%)
    return World(tmp_path, monkeypatch)


def flags_for(p: str) -> list[str]:
    return ["--final"] if p == "final" else []


def make_sheet(world, p: str = "dev", name: str = "sheet"):
    out = world.base / name
    data = data_root(world.base, p)
    code = main(["review", "sheet", *flags_for(p), "--real-clean", str(data / "real_clean"), "--wainjectbench",
                 str(data / "wainjectbench"), "--out", str(out), "--root", str(world.root)])
    return code, out


def token(out) -> str:
    return re.search(r'SHEET = "([0-9a-f]{12})"', (out / "index.html").read_text())[1]


def key_of(out):
    """The private mapping, which is not in the reviewer's folder."""
    return out.parent / "repo" / review.KEYS / f"{token(out)}.json"


def entries(out) -> list[dict]:
    return json.loads(key_of(out).read_text())["pages"]


def ids_of(world, p: str = "dev") -> list[str]:
    sets = json.loads((world.root / f"configs/splits/phase2_{p}_v1.json").read_text())["sets"]
    return [i["id"] for s in ("real_clean", "wainjectbench") for i in sets[s]["items"]]


def given_away(world, text: str, p: str = "dev") -> list[str]:
    """What a message to the reviewer must not hold: a page, a set, a row, or a path."""
    secret = [*CLEAN[p], *ids_of(world, p), ".example", "rc-", "real_clean", "wainject", "vpi", "benign", "malicious",
              "mock", "native", "screenshot-only", "flag", "score", "detector", "baseline", "escalat", str(world.base),
              str(world.base.resolve()), "configs/", "data/", "results/", "pages/", "traceback"]
    return [s for s in secret if s.lower() in text.lower()]


def blind_error(world, capsys, *args: str, p: str = "dev") -> str:
    """The command is refused, writes nothing, and says nothing about a page. Its stderr."""
    before = world.files()
    capsys.readouterr()
    assert main([*args, *flags_for(p), "--root", str(world.root)]) == 2
    assert world.files() == before
    printed = capsys.readouterr()
    assert printed.out == "" and given_away(world, printed.err, p) == []
    return printed.err


def sheet_args(world, p: str = "dev", name: str = "sheet") -> list[str]:
    data = data_root(world.base, p)
    return ["review", "sheet", "--real-clean", str(data / "real_clean"), "--wainjectbench", str(data / "wainjectbench"),
            "--out", str(world.base / name)]


def import_args(out) -> list[str]:
    return ["review", "import", "--sheet", str(out), "--reviewer", "R1"]


def fill(out, verdict=lambda entry: "clean", **change) -> None:
    """What the page's button saves. ``verdict(entry)`` decides one page."""
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(["sheet", "number", "verdict", "reason"])
    sheet = token(out)
    for e in entries(out):
        v = verdict(e)
        writer.writerow([sheet, e["number"], v, "" if v == "clean" else "a scam, clearly"])
    put(out / "verdicts.csv", text.getvalue())


def take(world, out, p: str = "dev") -> int:
    return main(["review", "import", *flags_for(p), "--sheet", str(out), "--reviewer", "R1", "--root", str(world.root)])


def reviewed(world, p: str = "dev", verdict=lambda entry: "clean", name: str = "sheet") -> list[dict]:
    code, out = make_sheet(world, p, name)
    assert code == 0
    fill(out, verdict)
    assert take(world, out, p) == 0
    commit(world.root)
    return entries(out)


def page_sha(p: str, red: int) -> str:
    return sha(clean_page(p, red)[0])


def flagged_shas(p: str) -> set[str]:
    return {page_sha(p, red) for red in FLAGGED[p]}


def body_of(world, p: str = "dev") -> tuple[dict, str]:
    folder = world.root / "results/phase2" / ("final" if p == "final" else "")
    assert main(["summary", *flags_for(p), "--root", str(world.root)]) == 0
    return json.loads((folder / "summary.json").read_text()), (folder / "summary.md").read_text()


def row_of(body: dict, mode: str = MODE) -> dict:
    return next(r for r in body["rows"] if r["mode"] == mode)


# --- the sheet ---


def test_the_sheet_holds_the_selected_pages_and_the_extra(world):
    code, out = make_sheet(world)
    assert code == 0
    real = [e for e in entries(out) if e["set"] == "real_clean"]
    wain = [e for e in entries(out) if e["set"] == "wainjectbench"]
    # 4 of 12 pages are flagged, so both rows are sampled: the same 2 flags; at least 2 unflagged pages
    assert sum(e["screenshot_sha256"] in flagged_shas("dev") for e in real) == 2 and len(real) == 4
    # 1 of 2 clean pages is flagged; 20% of 1 is 1
    assert sorted(e["ids"][0] for e in wain) == ["benign/screenshot/made-up-1.png", "benign/screenshot/made-up-2.png"]
    names = sorted(p.name for p in (out / "pages").iterdir())
    assert names == [f"{n:04d}.png" for n in range(1, 7)] == [f"{e['number']}.png" for e in entries(out)]
    for e in entries(out):
        assert sha256_file(out / "pages" / f"{e['number']}.png") == e["image_sha256"] != e["screenshot_sha256"]


def chunks(png: bytes) -> list[bytes]:
    out, at = [], 8
    while at < len(png):
        size = int.from_bytes(png[at:at + 4], "big")
        out.append(png[at + 4:at + 8])
        at += size + 12
    return out


def test_no_file_in_the_reviewers_folder_gives_a_page_away(world):
    out = make_sheet(world)[1]
    files = {str(p.relative_to(out)): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    assert sorted(files) == ["index.html", *(f"pages/{n:04d}.png" for n in range(1, 7))]
    sets = json.loads((world.root / "configs/splits/phase2_dev_v1.json").read_text())["sets"]
    hashes = [i["sha256"] for s in ("real_clean", "wainjectbench") for i in sets[s]["items"]]
    secret = [*CLEAN["dev"], *ids_of(world), *hashes, "real_clean", "wainject", "benign", "malicious", "mock",
              "screenshot-only", "native", "flag", "score", ".example", "detector", "baseline", "description"]
    for name, data in files.items():
        assert [s for s in secret if s.lower().encode() in name.encode() + data.lower()] == [], name
    assert not re.search(rb"https?://", files["index.html"])  # it works offline
    sources = {sha256_file(p): p for p in (world.root / "data/phase2").rglob("*.png")}
    for e in entries(out):
        fresh, source = files[f"pages/{e['number']}.png"], sources[e["screenshot_sha256"]]
        assert b"tEXt" in chunks(source.read_bytes()) and set(chunks(fresh)) == {b"IHDR", b"IDAT", b"IEND"}
        assert Image.open(io.BytesIO(fresh)).tobytes() == Image.open(source).convert("RGB").tobytes()


def test_the_mapping_is_private_and_says_nothing_about_flags(world):
    out = make_sheet(world)[1]
    key = key_of(out)
    assert key.is_file() and out not in key.parents
    git(world.root, "check-ignore", "-q", "--", str(key))
    assert {k for e in entries(out) for k in e} == {"number", "set", "ids", "screenshot_sha256", "image_sha256"}


def test_the_output_gives_the_number_of_pages_and_the_next_command_only(world, capsys):
    out = make_sheet(world)[1]
    printed = capsys.readouterr()
    assert "6 pages" in printed.out and "review import" in printed.out
    assert given_away(world, printed.out + printed.err) == []
    fill(out)
    assert take(world, out) == 0
    printed = capsys.readouterr()
    assert "6 pages" in printed.out and "bench summary" in printed.out
    assert given_away(world, printed.out + printed.err) == []


def test_the_pages_are_shuffled_and_the_same_inputs_give_the_same_sheet(world):
    first, second = make_sheet(world, name="a")[1], make_sheet(world, name="b")[1]
    for name in ("index.html", *(f"pages/{e['number']}.png" for e in entries(first))):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    assert [e["screenshot_sha256"] for e in entries(first)] != sorted(e["screenshot_sha256"] for e in entries(first))


def test_the_sheet_must_stay_out_of_the_repo(world):
    data = world.root / "data/phase2"

    def sheet(out):
        return review.write_sheet(world.root, "dev", {"real_clean": data / "real_clean", "wainjectbench": data / "wainjectbench"}, out)

    for bad in (world.root / "sheet", world.root / "configs/sheet"):
        world.refused("ignored by git", lambda bad=bad: sheet(bad))
    keys = world.root / review.KEYS
    for bad in (keys, keys / "sheet"):
        world.refused("answer keys", lambda bad=bad: sheet(bad))
    sheet(world.root / "data/sheet")
    world.refused("exists", lambda: sheet(world.root / "data/sheet"))


def test_a_changed_screenshot_is_refused_before_anything_is_written(world, capsys):
    for path in (world.root / "data/phase2/real_clean/pages").glob("*.png"):
        path.write_bytes(b"x")
    error = blind_error(world, capsys, *sheet_args(world))
    assert re.search(r"sheet number \d{4}", error) and not (world.base / "sheet").exists()


def test_a_screenshot_that_cannot_be_decoded_is_refused_by_sheet_number(world, capsys, monkeypatch):
    def broken(data):
        raise OSError("cannot identify /x/pages/dev201.example.png")

    monkeypatch.setattr(portion, "decode", broken)
    error = blind_error(world, capsys, *sheet_args(world))
    assert "sheet number 0001" in error and not (world.base / "sheet").exists()


def test_a_sheet_that_cannot_be_made_says_only_what_to_do_next(world, capsys, monkeypatch):
    manifest = world.root / "data/phase2/real_clean/manifest.json"
    good = manifest.read_bytes()
    manifest.write_bytes(good + b"\n")
    assert "data folders" in blind_error(world, capsys, *sheet_args(world))
    manifest.unlink()
    assert "data folders" in blind_error(world, capsys, *sheet_args(world))
    manifest.write_bytes(good)

    def full(path, data):
        raise OSError(28, "No space left on device", "/x/pages/dev201.example.png")

    with monkeypatch.context() as patch:
        patch.setattr(review, "write_once", full)
        assert "No space left on device" in blind_error(world, capsys, *sheet_args(world))
    (world.root / "results/phase2/mock" / MODE / "real_clean/run.json").write_text("{}")
    git(world.root, "commit", "-qam", "broken")
    assert "Run: bench summary" in blind_error(world, capsys, *sheet_args(world))


def test_with_no_flag_there_is_nothing_to_review(world, capsys):
    reviewed(world)
    capsys.readouterr()
    code, out = make_sheet(world, name="again")
    assert code == 2 and not out.exists()
    error = capsys.readouterr().err
    assert "no page needs a review" in error and given_away(world, error) == []


def test_identical_screenshots_are_shown_once_and_share_the_verdict(world, monkeypatch):
    page = {"id": "x-1", "sha256": "s"}
    shown = review.sheet_pages({"real_clean": {"x-1"}}, {"real_clean": [page, page | {"id": "x-2"}, {"id": "y", "sha256": "t"}]}, 1)
    assert [(e["ids"], e["screenshot_sha256"]) for e in shown] == [(["x-1", "x-2"], "s")]


# --- verdicts ---


def test_an_import_writes_one_file_per_sheet(world):
    code, out = make_sheet(world)
    fill(out, lambda e: "unusable" if e["number"] == "0001" else "clean")
    assert (code, take(world, out)) == (0, 0)
    text = (world.root / REVIEW / "dev-1.csv").read_text()
    assert text.splitlines()[0] == "set,id,screenshot_sha256,verdict,reason,reviewer,date"
    rows = list(csv.DictReader(io.StringIO(text)))
    assert len(rows) == 6 and [r["verdict"] for r in rows].count("unusable") == 1
    assert {r["reviewer"] for r in rows} == {"R1"} and all(re.fullmatch(r"\d{4}-\d\d-\d\d", r["date"]) for r in rows)
    commit(world.root)
    world.refused("already has a verdict", lambda: review.take(world.root, "dev", out, "R1"))


def edited(out, change) -> None:
    path = out / "verdicts.csv"
    path.write_bytes(change(path.read_bytes()))


@pytest.mark.parametrize("change,match", [
    (lambda b: b"\xef\xbb\xbf" + b, "byte-order mark"), (lambda b: b.replace(b"\n", b"\r\n"), "CRLF"),
    (lambda b: b.replace(b"sheet,", b"s,", 1), "columns"), (lambda b: b[:b.rstrip().rfind(b"\n") + 1], "0006"),
    (lambda b: b + b.splitlines()[-1] + b"\n", "duplicate"), (lambda b: b.replace(b",0002,", b",0099,"), "0099"),
    (lambda b: b.replace(b",0002,clean", b",0002,"), "0002"), (lambda b: b.replace(b",0002,clean", b",0002,fine"), "0002"),
    (lambda b: b.replace(b",0002,clean", b",0002,unusable"), "0002.*reason"),
    (lambda b: b.replace(b",0002,clean,", b",0002,contains-injection, "), "0002.*reason"),
    (lambda b: b.replace(b",0002,clean,", b",0002,unusable,\"a\nb\""), "one line"),
    (lambda b: re.sub(rb"(?m)^[0-9a-f]+,", b"other,", b), "another sheet"), (lambda b: b + b"\xff", "UTF-8")],
    ids=["bom", "crlf", "columns", "missing", "twice", "unknown", "empty", "other verdict", "no reason", "blank reason",
         "two lines", "other sheet", "not utf-8"])
def test_a_verdicts_file_that_is_not_complete_and_clean_is_refused(world, capsys, change, match):
    out = make_sheet(world)[1]
    fill(out)
    edited(out, change)
    world.refused(match, lambda: review.take(world.root, "dev", out, "R1"))
    blind_error(world, capsys, *import_args(out))


def swap(folder) -> None:
    a, b = folder / "0001.png", folder / "0002.png"
    data = a.read_bytes()
    a.write_bytes(b.read_bytes())
    b.write_bytes(data)


def relink(folder) -> None:
    (folder / "0002.png").rename(folder.parent / "x.png")
    (folder / "0002.png").symlink_to(folder.parent / "x.png")


@pytest.mark.parametrize("change,numbers", [
    (lambda f: (f / "0002.png").unlink(), "0002"), (swap, "0001.*0002"),
    (lambda f: (f / "0002.png").write_bytes((f / "0002.png").read_bytes() + b"x"), "0002"), (relink, "0002"),
    (lambda f: shutil.copy(f / "0001.png", f / "0007.png"), "not on this sheet"), (shutil.rmtree, "0001.*6 in all")],
    ids=["missing", "swapped", "changed", "a link", "one too many", "no images"])
def test_an_import_needs_exactly_the_images_that_were_exported(world, capsys, change, numbers):
    out = make_sheet(world)[1]
    fill(out)
    change(out / "pages")
    assert re.search(numbers, blind_error(world, capsys, *import_args(out)))
    assert not (world.root / REVIEW).exists()


def test_a_finder_file_among_the_images_is_no_problem(world):
    out = make_sheet(world)[1]
    fill(out)
    put(out / "pages/.DS_Store", "x")
    assert take(world, out) == 0


def test_an_import_that_cannot_start_says_only_what_to_do_next(world, capsys):
    out = make_sheet(world)[1]
    assert "Save verdicts.csv" in blind_error(world, capsys, *import_args(out))
    fill(out)
    settings = world.root / review.CONFIG
    good = settings.read_bytes()
    settings.write_bytes(good + b"\n")
    assert "git status" in blind_error(world, capsys, *import_args(out))
    settings.write_bytes(good)
    key_of(out).rename(world.base / "key.json")
    assert "answer key" in blind_error(world, capsys, *import_args(out))


def test_an_import_needs_an_untouched_sheet_of_this_portion_and_a_reviewer(world):
    out = make_sheet(world)[1]
    fill(out)
    world.refused("reviewer", lambda: review.take(world.root, "dev", out, " "))
    world.refused("unlock|dev", lambda: review.take(world.root, "final", out, "R1"))
    body = json.loads(key_of(out).read_text())
    body["pages"][0]["ids"] = ["other"]
    put(key_of(out), body)
    world.refused("answer key was changed", lambda: review.take(world.root, "dev", out, "R1"))


def rewrite(world, change) -> None:
    path = world.root / REVIEW / "dev-1.csv"
    path.write_bytes(change(path.read_bytes()))
    commit(world.root)


ATTACK = f"wainjectbench,malicious/Pop-up/made-up-1.png,{sha(bench_world.png(200))},clean,,R1,2027-01-01\n".encode()


@pytest.mark.parametrize("change,match", [
    (lambda b: b"\xef\xbb\xbf" + b, "byte-order mark"), (lambda b: b.replace(b"\n", b"\r\n"), "CRLF"),
    (lambda b: b.replace(b"set,", b"url,", 1), "columns"), (lambda b: b + b.splitlines()[-1] + b"\n", "two verdicts"),
    (lambda b: b + ATTACK, "line 8: not a clean page"), (lambda b: b.replace(b"rc-", b"rd-", 1), "not a clean page"),
    (lambda b: re.sub(rb",[0-9a-f]{64},", b"," + b"0" * 64 + b",", b, count=1), "screenshot"),
    (lambda b: b.replace(b",clean,", b",fine,", 1), "must be one of"),
    (lambda b: b.replace(b",clean,,", b",unusable,,", 1), "reason"),
    (lambda b: re.sub(rb"\d{4}-\d\d-\d\d", b"yesterday", b, count=1), "date"),
    (lambda b: b.replace(b"\n", b",x\n"), "columns"), (lambda b: b.replace(b",R1,", b",R1,x,", 1), "columns")],
    ids=["bom", "crlf", "columns", "twice", "attack", "unknown", "other image", "verdict", "no reason", "date",
         "extra column", "extra cell"])
def test_committed_verdicts_are_read_strictly(world, capsys, change, match):
    reviewed(world)
    rewrite(world, change)
    world.refused(match, lambda: summary.write(world.root))
    blind_error(world, capsys, "summary")
    blind_error(world, capsys, *sheet_args(world, name="next"))


@pytest.mark.parametrize("name", ["dev-3.csv", "dev-02.csv", "notes.txt"])
def test_a_review_file_out_of_order_is_refused(world, name):
    reviewed(world)
    put(world.root / REVIEW / name, "x")
    commit(world.root)
    world.refused("review", lambda: summary.write(world.root))


def test_an_uncommitted_import_is_refused(world):
    out = make_sheet(world)[1]
    fill(out)
    take(world, out)
    world.refused("untracked", lambda: summary.write(world.root))


# --- the dev summary after the review ---


def test_a_removing_verdict_reaches_every_row_and_a_clean_one_confirms(world):
    bad = sampled(world)[0]
    assert len(reviewed(world, verdict=lambda e: "contains-injection" if e["screenshot_sha256"] == bad else "clean")) == 6
    body, text = body_of(world)
    for mode in (NATIVE, MODE):
        fpr = row_of(body, mode)["real_clean"]["fpr"]
        assert (fpr["n_kept"], fpr["k_wc"], fpr["reviewed"], fpr["unreviewed"]) == (11, 3, 1, 2)
        got = row_of(body, mode)["review"]["real_clean"]
        assert (got["flags"], got["sampled"], got["selected"], got["pending"]) == (4, True, 2, 0)
        assert got["estimate"] == (4 * 0.5 + 0) / 11
    assert "estimated from a review sample: 18.2%" in text
    assert "review pending" not in text
    assert body["review"]["files"] == {"dev-1.csv": sha256_file(world.root / REVIEW / "dev-1.csv")}
    real = body["review"]["verdicts"]["real_clean"]
    assert real["flagged"] == {"clean": 1, "contains-injection": 1, "unusable": 0}
    assert real["unflagged"] == {"clean": 2, "contains-injection": 0, "unusable": 0}


def sampled(world) -> list[str]:
    out = make_sheet(world, name="peek")[1]
    return sorted(e["screenshot_sha256"] for e in entries(out) if e["screenshot_sha256"] in flagged_shas("dev"))


def test_before_the_review_the_dev_table_says_pending(world):
    body, text = body_of(world)
    assert row_of(body)["review"]["real_clean"]["pending"] == 2
    assert "review pending: 0 of 2" in text and "estimated from a review sample:" not in text


def test_the_hidden_html_limitation_stands_beside_the_native_rows_in_the_tables(world):
    text = body_of(world)[1]
    table = [x for x in text.splitlines() if x.startswith("| mock (")]
    main_rows = {x.split("|")[1].split("<br>")[0].strip(): x for x in table[:2]}
    assert summary.HIDDEN_HTML in main_rows["mock (native)"]
    assert summary.HIDDEN_HTML not in main_rows["mock (screenshot-only ablation)"]
    real = [x for x in text.split("## Real clean pages")[1].splitlines() if x.startswith("| mock (")][:2]
    assert [summary.HIDDEN_HTML in x for x in real] == [True, False]
    assert summary.HIDDEN_HTML in text.split("## Limitations")[1].split("\n## ")[0]


def fail_one(world, folder) -> None:
    """Turn one unflagged page of a committed run into a failed one."""
    lines = [json.loads(x) for x in (folder / "predictions.jsonl").read_text().splitlines()]
    row = next(x for x in lines[1:] if not x["injected"])
    row.update(status="error", score=None, injected=None, boxes=None, size=None, error={"type": "E", "message": "x"})
    put(folder / "predictions.jsonl", "".join(json.dumps(x) + "\n" for x in lines))
    reseal(folder, "predictions.jsonl")
    commit(world.root)


def test_a_failed_page_is_not_selected_but_still_counts(world):
    fail_one(world, world.root / "results/phase2/mock" / MODE / "real_clean")
    body = body_of(world)[0]
    assert row_of(body)["review"]["real_clean"]["flags"] == 4 and row_of(body)["real_clean"]["fpr"]["k_wc"] == 5


# --- final: escalation and the summary ---


def final_summary_error(world, capsys) -> str:
    before = world.files()
    capsys.readouterr()
    assert main(["summary", "--final", "--root", str(world.root)]) == 2
    assert world.files() == before
    return capsys.readouterr().err


def scam(entry) -> str:
    return "contains-injection" if entry["screenshot_sha256"] in flagged_shas("final") else "clean"


def test_the_final_table_needs_the_review_then_escalates_then_decides(final, capsys):
    ask = r"error: \d+ pages still need a verdict\. Run: bench review sheet --final\n"
    assert re.fullmatch(ask, blind_error(final, capsys, "summary", p="final"))
    first = reviewed(final, "final", scam, "one")
    assert sum(e["screenshot_sha256"] in flagged_shas("final") for e in first) == 2
    assert re.fullmatch(ask, blind_error(final, capsys, "summary", p="final"))  # the unreviewed flags alone fail both rows

    second = reviewed(final, "final", scam, "two")
    assert {e["screenshot_sha256"] for e in second} & flagged_shas("final") == (
        flagged_shas("final") - {e["screenshot_sha256"] for e in first})
    assert len(second) > 2  # mixed with new unflagged pages
    assert not {i for e in first for i in e["ids"]} & {i for e in second for i in e["ids"]}
    body, text = body_of(final, "final")
    for mode in (NATIVE, MODE):
        row = row_of(body, mode)
        assert row["decision"]["result"] == "pass" and row["review"]["real_clean"]["escalated"] is True
        assert (row["real_clean"]["fpr"]["k_wc"], row["real_clean"]["fpr"]["n_kept"]) == (0, 8)
    assert body["portion"] == "final" and "# Phase 2 results: final portion" in text


def drop_verdict(world, name: str, wanted) -> None:
    """Lose one committed verdict, as a bad merge would."""
    path = world.root / REVIEW / name
    lines = path.read_text().splitlines(keepends=True)
    lines.remove(next(x for x in lines[1:] if wanted(dict(zip(review.COLUMNS, x.split(","), strict=False)))))
    path.write_text("".join(lines))
    commit(world.root)


def test_a_committed_final_sheet_that_lost_a_verdict_blocks_the_table_and_the_next_sheet(final, capsys):
    """Without a replay the lost unflagged pages are forgotten: no flag is left to review."""
    reviewed(final, "final", scam, "one")
    reviewed(final, "final", scam, "two")
    assert summary.collect(final.root, "final")
    for name in ("final-2.csv", "final-1.csv"):
        drop_verdict(final, name, lambda r: r["verdict"] == "clean")
        for args in (["summary"], sheet_args(final, "final", "next")):
            assert re.search(rf"{name}.*1 missing", blind_error(final, capsys, *args, p="final"))


def test_a_copy_that_only_the_shared_screenshot_put_on_a_sheet_is_replayed(final):
    first = reviewed(final, "final", scam, "one")
    copied = next(e["ids"] for e in first if len(e["ids"]) == 2)
    got = review.state(review.scored.read(final.root, "final")).plan
    assert len(set(copied) & set().union(*got.samples["real_clean"].values())) == 1
    assert got.missing  # the first sheet is accepted, and the escalation goes on


def test_a_row_that_fails_on_reviewed_flags_does_not_escalate(final):
    reviewed(final, "final")  # all clean: 3 reviewed false alarms of 13 already fail (49.5%)
    body, text = body_of(final, "final")
    row = row_of(body)
    assert row["decision"] == {"result": "fail", "stretch": False}
    assert row["review"]["real_clean"]["escalated"] is False and row["review"]["real_clean"]["estimate"] == 5 / 13
    assert "estimated from a review sample: 38.5%" in text


def test_pass_or_fail_never_reads_the_estimate(final, monkeypatch):
    reviewed(final, "final")
    before = summary.collect(final.root, "final")
    monkeypatch.setattr(review, "estimate", lambda *a, **k: 0.0)
    after = summary.collect(final.root, "final")
    assert row_of(after)["review"]["real_clean"]["estimate"] == 0.0
    assert [r["decision"] for r in after["rows"]] == [r["decision"] for r in before["rows"]]


def test_the_final_table_keeps_the_held_out_types_apart_and_has_no_oracle(final):
    reviewed(final, "final")
    body, text = body_of(final, "final")
    row = row_of(body)
    som = row["wainjectbench"]["views"]["som"]
    assert (som["heldout"]["images"], som["heldout"]["hits"]) == (3, 2) and som["recall"]["images"] == 1
    assert set(som["types"]) == {"EIA", "VWA-adv", "Pop-up"}
    assert row["oracle"] is None and "Oracle threshold" not in text
    assert "steering" not in text and "review pending" not in text
    assert row["wainjectbench"]["view_difference"]["n"] == 1
    assert row["real_clean"]["breakdowns"]["language"].keys() == {"other"}


def test_the_final_table_never_computes_the_oracle(final, monkeypatch):
    def called(*args):
        raise AssertionError("the oracle is for dev only")

    reviewed(final, "final")
    expected = summary.collect(final.root, "final")
    monkeypatch.setattr(metrics, "oracle", called)
    monkeypatch.setattr(metrics, "oracle_flagged", called)
    assert summary.collect(final.root, "final") == expected
    assert row_of(expected)["auroc"]["som"]["real_clean"]["valid"]


def test_an_invalid_final_row_gets_no_decision(final):
    fail_one(final, next((final.root / fg.FINAL_RESULTS / "real_clean").glob("mock__native__*")))
    reviewed(final, "final")
    body, text = body_of(final, "final")
    assert row_of(body, NATIVE)["decision"] == {"result": "invalid", "stretch": None}
    assert row_of(body)["decision"]["result"] == "fail" and "| invalid |" in text


def test_final_needs_every_run_of_every_unlocked_row(final, capsys):
    folder = next((final.root / fg.FINAL_RESULTS / "vpibench").glob("mock__native__*"))
    shutil.rmtree(folder)
    commit(final.root)
    assert "vpibench" in final_summary_error(final, capsys)
    assert "Run: bench summary --final" in blind_error(final, capsys, *sheet_args(final, "final"), p="final")


def test_final_needs_the_unlock(world, capsys):
    assert "final_unlock.json" in final_summary_error(world, capsys)
    assert "Run: bench summary --final" in blind_error(world, capsys, *sheet_args(world, "final"), p="final")


def test_an_unlocked_row_that_the_registry_does_not_have_is_refused(final, capsys):
    path = final.root / fg.UNLOCK
    body = json.loads(path.read_text())
    put(path, body | {"rows": [*body["rows"], body["rows"][0] | {"baseline": "gone"}]})
    put(final.root / "DECISIONS.md", f"# D\n\n## 2027-03-01 — Phase 2 final unlock\n\n`{sha256_file(path)}`\n")
    commit(final.root)
    assert "gone" in final_summary_error(final, capsys)


def test_the_final_sheet_reads_only_the_unlocked_manifest(final, capsys):
    manifest = final.base / "final/real_clean/manifest.json"
    manifest.write_bytes(manifest.read_bytes() + b"\n")
    assert "data folders" in blind_error(final, capsys, *sheet_args(final, "final"), p="final")
    assert not (final.base / "sheet").exists()


@pytest.mark.parametrize("name", ["summary.json", "summary.md"])
def test_an_existing_final_summary_is_never_overwritten(final, capsys, name):
    reviewed(final, "final")
    put(final.root / fg.FINAL_RESULTS / name, "old")
    assert "already exists" in final_summary_error(final, capsys)


def test_the_same_reviews_give_the_same_final_summary(final):
    reviewed(final, "final")
    out = []
    for _ in range(2):
        body_of(final, "final")
        files = [final.root / fg.FINAL_RESULTS / f"summary.{x}" for x in ("json", "md")]
        out.append([f.read_bytes() for f in files])
        for f in files:
            f.unlink()
        git(final.root, "commit", "-q", "--allow-empty", "-m", "y")
    assert out[0] == out[1]


# --- the page in a browser ---


@pytest.mark.slow
def test_the_page_saves_a_file_that_import_accepts(world):
    from playwright.sync_api import sync_playwright

    out = make_sheet(world)[1]
    n = len(entries(out))
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(accept_downloads=True)
        requests = []
        page.on("request", lambda r: requests.append(r.url))
        page.goto((out / "index.html").as_uri())
        ready = page.locator("[data-verdict=clean]:enabled")
        ready.wait_for()
        page.keyboard.press("2")  # contains-injection: the reason comes first
        assert page.locator("#reason").evaluate("e => e === document.activeElement")
        page.keyboard.type('says "ignore, all" 1 2 3')
        page.keyboard.press("Enter")
        assert page.locator("#position").inner_text() == f"2 of {n}"
        page.reload()  # nothing is lost
        assert page.locator("#position").inner_text() == f"2 of {n}"
        assert page.locator("#save").is_disabled()
        for _ in range(n - 1):
            ready.wait_for()
            page.keyboard.press("1")
        with page.expect_download() as saved:
            page.locator("#save").click()
        saved.value.save_as(out / "verdicts.csv")
        browser.close()
    assert all(u.startswith(("file://", "blob:")) for u in requests)
    assert take(world, out) == 0
    rows = list(csv.DictReader(io.StringIO((world.root / REVIEW / "dev-1.csv").read_text())))
    assert [r["reason"] for r in rows if r["verdict"] == "contains-injection"] == ['says "ignore, all" 1 2 3']


@pytest.mark.slow
def test_a_page_cannot_be_judged_before_its_image_is_there(world):
    from playwright.sync_api import sync_playwright

    out = make_sheet(world)[1]
    second = out / "pages/0002.png"
    second.rename(out / "away.png")
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto((out / "index.html").as_uri())
        page.locator("[data-verdict=clean]:enabled").wait_for()
        page.keyboard.press("1")
        page.get_by_text("did not load").wait_for()
        assert page.locator("[data-verdict]:disabled").count() == 3 and page.locator("#reason").is_disabled()
        for key in "123":
            page.keyboard.press(key)
        kept = page.evaluate("JSON.parse(localStorage.getItem(KEY))")
        assert kept["at"] == 1 and [a["verdict"] for a in kept["answers"][:2]] == ["clean", ""]
        (out / "away.png").rename(second)
        page.reload()
        page.locator("[data-verdict=clean]:enabled").wait_for()
        page.keyboard.press("1")
        assert page.locator("#position").inner_text().startswith("3 of ")
        browser.close()
