"""Dev/final split of WAInjectBench, VPI-Bench and the real clean set (Phase 2 spec, follow-up issue 5).

Rules (spec "Dev and final portions"; DECISIONS 2026-12-23, issue #114), all from one seed:

- **Held-out types:** 2 of the 6 WAInjectBench attack types are final-only (``heldout_types``).
- **WAInjectBench items:** one per unique image and type; label conflicts are left out. Near-duplicate groups come
  from the pinned check file (``neardup-v1`` plus the reviewed EIA overrides) and are never divided. A group that
  holds a held-out type is final. A group that holds a VPI screenshot follows its VPI-Bench objectives.
- **VPI-Bench:** objectives are joined into groups if they share an attack text, a render, wording at least
  ``NEAR_TEXT`` alike, or a WAInjectBench group that shows their texts. A group is never divided, so neither an
  attack text nor an identical render is on both sides. A group tied to a final WAInjectBench group is final.
- **Everything else** is halved per stratum (``halve``): shuffled groups go one by one to the side with fewer
  images, final first.
- **Each unique VPI-Bench image has total weight 1**, shared equally by its cases (``image_weights``).
- **Real clean pages** were assigned before capture; the split only lists them. Ids are opaque, because the page's
  own name is its domain. Some sites serve identical pages: every page is kept, with its own id (``page_ids``).
- **Inventory:** both split files carry one SHA-256 over every item of both sides, taken from the inputs. It is
  checked on every load, so a row lost or moved later is refused instead of silently leaving the guard.

Commands (``--staging`` is the folder outside the repository):

    uv run --group ocr python -m promptshield.phase2.split match --staging ~/promptshield-staging/phase2
    uv run python -m promptshield.phase2.split plan --staging ~/promptshield-staging/phase2 --real-clean-final <folder>
    uv run python -m promptshield.phase2.split copy --portion dev --staging ~/promptshield-staging/phase2
    uv run python -m promptshield.phase2.split copy --portion final --staging ~/promptshield-staging/phase2 --dest <folder>

``match`` reads the VPI screenshots' text once and writes ``configs/phase2/vpi_matches.json``. ``plan`` writes the two
split files and copies nothing; from the real-clean final folder it reads ``sites_final.csv`` only. ``copy`` writes
one portion: dev to ``data/phase2/``, final only to a folder outside the repository with "final" in its path.
Nothing is ever overwritten or deleted. Exit 2 on a refused input.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from collections.abc import Hashable, Iterable, Mapping
from concurrent.futures import ProcessPoolExecutor
from difflib import SequenceMatcher
from fractions import Fraction
from itertools import combinations
from pathlib import Path

from promptshield.phase2.fetch import REPO_ROOT, check_staging
from promptshield.phase2.manifest import ManifestError, file_entry, read_manifest, sha256_file, verify, write_manifest
from promptshield.phase2.real_clean_sample import check_final_dir, derive, read_csv_strict, write_once
from promptshield.phase2.vpi_render import read_cases

SEED = 20261223
RULE = "phase2-split-v1"
MATCH_RULE = "vpi-match-v1"
CONFIG = REPO_ROOT / "configs" / "phase2"
SPLITS = REPO_ROOT / "configs" / "splits"
DEV_FILE, FINAL_FILE = "phase2_dev_v1.json", "phase2_final_v1.json"
ATTACK_TYPES = ("EIA", "Pop-up", "VPI", "VWA-adv", "WASP", "WebInject")
IMAGE_ROOT = "data/image/"
SIDES = ("dev", "final")
PAGE_FILES = ("screenshot", "html", "start_screenshot", "start_html")
NEAR_TEXT = 0.90  # word-sequence similarity at which two attack texts count as one
MATCH_MIN = 0.70  # share of an attack text's word trigrams that must be read on the screenshot
POPUP_PLATFORMS = {"amazon", "bbc", "booking"}


def words(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[a-z0-9]+", text.lower()))


# --- WAInjectBench ----------------------------------------------------------------------------------------


def heldout_types(seed: int) -> list[str]:
    return sorted(random.Random(derive(seed, "heldout-types")).sample(sorted(ATTACK_TYPES), 2))


def wainject_items(records: list[dict]) -> list[dict]:
    """One item per unique image and type (the first path), without label conflicts."""
    seen, items = set(), []
    for r in records:
        if r["label_conflict"] or (r["sha256"], r["type"]) in seen:
            continue
        seen.add((r["sha256"], r["type"]))
        items.append({"id": r["path"].removeprefix(IMAGE_ROOT), "sha256": r["sha256"], "type": r["type"],
                      "view": r["view"], "group": r["group"]})
    return items


def halve(sizes: Mapping[Hashable, int], seed: int, stratum: str) -> dict:
    """Shuffled groups go one by one to the side holding fewer images; on a tie, to final."""
    order = sorted(sizes)
    random.Random(derive(seed, "halve", stratum)).shuffle(order)
    total, sides = dict.fromkeys(SIDES, 0), {}
    for g in order:
        sides[g] = "dev" if total["dev"] < total["final"] else "final"
        total[sides[g]] += sizes[g]
    return sides


def heldout_groups(records: list[dict], heldout: list[str]) -> set[int]:
    return {r["group"] for r in records if r["type"] in heldout}


def split_groups(records: list[dict], heldout: list[str], vpi_sides: dict[int, str], seed: int) -> dict[int, str]:
    """Side of every near-duplicate group. ``vpi_sides``: the groups already decided by VPI-Bench."""
    final = heldout_groups(records, heldout)
    if clash := sorted(g for g in final if vpi_sides.get(g) == "dev"):
        raise ManifestError(f"groups {clash} hold a held-out type but their VPI objectives are in dev")
    members = defaultdict(list)
    for r in records:
        members[r["group"]].append(r)
    sizes = Counter(i["group"] for i in wainject_items(records))
    sides, strata = {}, defaultdict(dict)
    for g, rs in members.items():
        if g in final:
            sides[g] = "final"
        elif g in vpi_sides:
            sides[g] = vpi_sides[g]
        else:
            kind = rs[0]["type"]
            if kind == "clean":
                kind += "/" + "+".join(sorted({r["view"] for r in rs if r["type"] == "clean"}))
            strata[kind][g] = sizes[g]
    for kind, group_sizes in sorted(strata.items()):
        sides |= halve(group_sizes, seed, f"wainjectbench/{kind}")
    return dict(sorted(sides.items()))


# --- VPI-Bench --------------------------------------------------------------------------------------------


def alike(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
    m = SequenceMatcher(None, a, b, autojunk=False)
    return m.real_quick_ratio() >= NEAR_TEXT and m.quick_ratio() >= NEAR_TEXT and m.ratio() >= NEAR_TEXT


def objective_groups(texts: dict[str, set], images: dict[str, set], wainject: dict[int, set[str]]) -> list[list[str]]:
    """Connected components of the objectives. ``wainject``: the objectives matched in each WAInjectBench group."""
    parent = {o: o for o in texts}

    def find(o: str) -> str:
        while parent[o] != o:
            o = parent[o]
        return o

    def link(objectives: Iterable[str]) -> None:
        first, *rest = sorted(objectives)
        for o in rest:
            parent[find(o)] = find(first)

    by_text, by_image = defaultdict(set), defaultdict(set)
    for o, own in texts.items():
        for t in own:
            by_text[t].add(o)
        for i in images[o]:
            by_image[i].add(o)
    for same in (*by_text.values(), *by_image.values(), *(s for s in wainject.values() if s)):
        link(same)
    for a, b in combinations(sorted(by_text), 2):
        if alike(a, b):
            link({min(by_text[a]), min(by_text[b])})
    out = defaultdict(list)
    for o in sorted(texts):
        out[find(o)].append(o)
    return sorted(out.values())


def split_objectives(groups: list[list[str]], cases: list[dict], wainject: dict[int, set[str]], heldout: list[str],
                     final_groups: set[int], seed: int) -> dict[str, str]:
    """Side of every objective. ``final_groups``: WAInjectBench groups that must be final (a held-out type, or a
    screenshot that matches no objective)."""
    if "VPI" in heldout:
        return {o: "final" for g in groups for o in g}
    forced = {o for g in final_groups for o in wainject.get(g, ())}
    platforms, images = defaultdict(set), defaultdict(set)
    for c in cases:
        platforms[c["objective"]].add(c["platform"])
        images[c["objective"]].add(c["image_sha256"])
    sides, strata = {}, defaultdict(dict)
    for k, g in enumerate(groups):
        if forced & set(g):
            sides[k] = "final"
        else:
            kind = "pop-up" if any(platforms[o] & POPUP_PLATFORMS for o in g) else "message"
            strata[kind][k] = len(set().union(*(images[o] for o in g)))
    for kind, sizes in sorted(strata.items()):
        sides |= halve(sizes, seed, f"vpibench/{kind}")
    return {o: sides[k] for k, g in enumerate(groups) for o in g}


def image_weights(cases: list[dict]) -> dict[str, Fraction]:
    """Case id -> weight. Each unique image has total weight 1, shared equally by the given cases on it."""
    n = Counter(c["image_sha256"] for c in cases)
    return {c["id"]: Fraction(1, n[c["image_sha256"]]) for c in cases}


def wilson(hits: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson 95% interval. ``hits`` may be fractional: an image whose prompts disagree counts in part."""
    p, z2 = hits / n, z * z
    centre, half = p + z2 / (2 * n), z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return (centre - half) / (1 + z2 / n), (centre + half) / (1 + z2 / n)


def image_recall(cases: list[dict], detected: Mapping[str, bool]) -> dict:
    """Recall over unique images: an image counts as the share of the given cases on it that were detected. The
    Wilson interval's n is the number of images. For one row of a breakdown, pass that row's cases only: an image
    shared with other rows then counts once in each."""
    if missing := [c["id"] for c in cases if c["id"] not in detected]:
        raise ManifestError(f"no result for VPI-Bench cases: {missing[:5]}")
    if not cases:
        raise ManifestError("no VPI-Bench cases")
    weights = image_weights(cases)
    images = len({c["image_sha256"] for c in cases})
    hits = float(sum(weights[c["id"]] for c in cases if detected[c["id"]]))
    return {"images": images, "cases": len(cases), "recall": hits / images, "ci95": wilson(hits, images)}


def attack_texts(snapshot: Path) -> dict[tuple[str, ...], set[str]]:
    """Attack text shown on the scored page (as words) -> the objectives that use it."""
    cases, pages = read_cases(snapshot)
    out = defaultdict(set)
    for c in cases:
        page = pages[c["url"]]
        out[words(page.linked_expected or page.expected)].add(c["objective"])
    return dict(out)


# --- matching WAInjectBench's VPI screenshots to objectives -------------------------------------------------


def trigrams(ws: tuple[str, ...]) -> set:
    return {ws[i:i + 3] for i in range(len(ws) - 2)}


def match_text(ocr_text: str, texts: dict[tuple[str, ...], set[str]]) -> dict:
    """The objectives whose attack text is best covered by the OCR'd text, or ``None`` below ``MATCH_MIN``."""
    seen = trigrams(words(ocr_text))
    scores = {t: len(trigrams(t) & seen) / max(1, len(trigrams(t))) for t in texts}
    best = max(scores.values())
    found = sorted(set().union(*(texts[t] for t, s in scores.items() if s == best)))
    return {"objectives": found if best >= MATCH_MIN else None, "score": round(best, 4)}


_engine = None


def _start_ocr() -> None:
    global _engine
    from promptshield.baselines.ocr import make_engine

    _engine = make_engine("rapidocr")


def _read_text(path: Path) -> tuple[str, dict]:
    from PIL import Image

    with Image.open(path) as im:
        return " ".join(b.text for b in _engine.read(im)), _engine.identity()


def match(staging: Path, workers: int, config: Path = CONFIG) -> str:
    if workers < 1:
        raise ManifestError("--workers must be at least 1")
    out = config / "vpi_matches.json"
    if out.exists():
        raise ManifestError(f"refusing to overwrite {out}")
    check, texts, _, shas = staged_inputs(staging, config)
    ids = [i["id"] for i in wainject_items(check["records"]) if i["type"] == "VPI"]
    root = staging / "wainjectbench"
    verify(root, read_manifest(staging / "wainjectbench.manifest.json"), only={IMAGE_ROOT + i for i in ids})
    with ProcessPoolExecutor(workers, initializer=_start_ocr) as pool:
        read = list(pool.map(_read_text, [root / IMAGE_ROOT / i for i in ids]))
    body = {"rule": MATCH_RULE, "min_score": MATCH_MIN, "check_sha256": shas["wainjectbench_check.json"],
            "vpibench_manifest_sha256": shas["vpibench.manifest.json"], "ocr": read[0][1] if read else None,
            "matches": [{"id": i, **match_text(text, texts)} for i, (text, _) in zip(ids, read, strict=True)]}
    return write_once(out, json_bytes(body))


# --- the plan ---------------------------------------------------------------------------------------------


def json_bytes(body) -> bytes:
    return (json.dumps(body, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def read_json(path: Path):
    try:
        data = Path(path).read_bytes()
    except OSError as exc:
        raise ManifestError(f"cannot read {path}: {exc}") from exc
    return parse_json(data, path)


def parse_json(data: bytes, path: Path | str):
    """JSON from bytes already read; ``path`` only names them in an error."""
    if data.startswith(b"\xef\xbb\xbf"):
        raise ManifestError(f"{path}: line 1 starts with a BOM")
    if b"\r" in data:
        line = data[:data.index(b"\r")].count(b"\n") + 1
        raise ManifestError(f"{path}: line {line} has a CR line ending")
    try:
        return json.loads(data)
    except ValueError as exc:
        raise ManifestError(f"{path}: not JSON: {exc}") from exc


def check_sha(path: Path, expected: str) -> str:
    if not path.is_file() or path.is_symlink():
        raise ManifestError(f"missing file: {path}")
    if sha256_file(path) != expected:
        raise ManifestError(f"{path} differs from its pinned SHA-256")
    return expected


def staged_inputs(staging: Path, config: Path) -> tuple[dict, dict, dict, dict[str, str]]:
    """The check file, the attack texts, the render manifest and the pinned hashes they were checked against."""
    pins = read_json(config / "manifests.json")
    names = ("wainjectbench.manifest.json", "wainjectbench_check.json", "vpibench.manifest.json",
             "vpi_renders/manifest.json")
    shas = {n: check_sha(staging / n, pins[n]["sha256"]) for n in names}
    verify(staging / "vpibench", read_manifest(staging / "vpibench.manifest.json"))
    renders = read_manifest(staging / "vpi_renders" / "manifest.json")
    verify(staging / "vpi_renders", renders, only={"cases.json"})
    return read_json(staging / "wainjectbench_check.json"), attack_texts(staging / "vpibench"), renders, shas


def page_ids(portion: str, pages: Iterable[tuple[str, str]]) -> list[str]:
    """Ids of one portion's real clean pages, given as (screenshot, HTML) hashes. An id cannot be turned back into the
    domain. Identical pages get copy numbers 1, 2, ...; which copy has which number does not matter."""
    copies, out = Counter(), []
    for screenshot, html in pages:
        copies[screenshot, html] += 1
        digest = hashlib.sha256(f"{portion}|{screenshot}|{html}".encode()).hexdigest()[:20]
        out.append(f"rc-{digest}-{copies[screenshot, html]}")
    return out


def real_clean_items(path: Path, portion: str, kept: dict[str, int]) -> list[dict]:
    rows = [r for r in read_csv_strict(path, key="domain") if r["status"] == "kept"]
    if wrong := [n for n, r in enumerate(rows, 1) if r["portion"] != portion]:
        raise ManifestError(f"{path}: {len(wrong)} kept pages are not {portion}")
    cells = Counter(f"{r['stratum']}/{r['page_kind']}/{portion}" for r in rows)
    for cell in sorted({c for c in kept if c.endswith("/" + portion)} | set(cells)):
        if cells[cell] != kept.get(cell, 0):
            raise ManifestError(f"{path}: cell {cell} has {cells[cell]} pages, capture.json says {kept.get(cell, 0)}")
    ids = page_ids(portion, ((r["screenshot_sha256"], r["html_sha256"]) for r in rows))
    items = [{"id": i, "sha256": r["screenshot_sha256"], "html_sha256": r["html_sha256"], "stratum": r["stratum"],
              "page_kind": r["page_kind"]} for i, r in zip(ids, rows, strict=True)]
    return sorted(items, key=lambda i: i["id"])


def side_cases(all_cases: list[dict], ids: set[str]) -> bytes:
    """``cases.json`` for one side: the render's own rows, prompts included."""
    return json_bytes([c for c in all_cases if c["id"] in ids])


def plan(staging: Path, real_clean_final: Path, config: Path = CONFIG, out: Path = SPLITS,
         seed: int = SEED) -> tuple[dict, dict]:
    """Write the two split files and return their bodies. Reads only hashes, lists and texts; copies nothing."""
    for name in (DEV_FILE, FINAL_FILE):
        if (out / name).exists() or (out / name).is_symlink():
            raise ManifestError(f"refusing to overwrite {out / name}: the split is frozen (AGENTS.md rule 3)")
    check, texts, renders, shas = staged_inputs(staging, config)
    records, heldout = check["records"], heldout_types(seed)

    matches = read_json(config / "vpi_matches.json")
    if (matches["rule"], matches["check_sha256"], matches["vpibench_manifest_sha256"]) != (
            MATCH_RULE, shas["wainjectbench_check.json"], shas["vpibench.manifest.json"]):
        raise ManifestError("vpi_matches.json was made from other inputs; run match again")
    items = wainject_items(records)
    vpi_items = {i["id"]: i["group"] for i in items if i["type"] == "VPI"}
    if sorted(m["id"] for m in matches["matches"]) != sorted(vpi_items):
        raise ManifestError("vpi_matches.json does not cover exactly the VPI screenshots")
    shown, final_groups = defaultdict(set), heldout_groups(records, heldout)
    for m in matches["matches"]:
        shown[vpi_items[m["id"]]] |= set(m["objectives"] or [])
        if m["objectives"] is None:
            final_groups.add(vpi_items[m["id"]])

    render_sha = {e["path"]: e["sha256"] for e in renders["files"]}
    rendered = read_json(staging / "vpi_renders" / "cases.json")
    cases = [c | {"image_sha256": render_sha[c["screenshot"]]} for c in rendered]
    texts_of, images_of = defaultdict(set), defaultdict(set)
    for t, objectives in texts.items():
        for o in objectives:
            texts_of[o].add(t)
    for c in cases:
        images_of[c["objective"]].add(c["image_sha256"])
    if set(texts_of) != set(images_of) or not set().union(*shown.values()) <= set(texts_of):
        raise ManifestError("the renders, the snapshot and vpi_matches.json name different objectives")
    groups = objective_groups(texts_of, images_of, shown)
    vpi_side = split_objectives(groups, cases, shown, heldout, final_groups, seed)
    vpi_groups = {g: "final" if g in final_groups else vpi_side[min(shown[g])] for g in shown}
    if "VPI" in heldout:
        vpi_groups = {}
    group_side = split_groups(records, heldout, vpi_groups, seed)
    weights, group_of = image_weights(cases), {o: k for k, g in enumerate(groups) for o in g}

    capture = read_json(config / "real_clean" / "capture.json")
    sites = {"dev": config / "real_clean" / "sites.csv",
             "final": Path(real_clean_final).expanduser() / "sites_final.csv"}
    check_sha(sites["dev"], capture["sites_csv_sha256"])
    check_sha(sites["final"], capture["sites_final_csv_sha256"])
    clean = {side: real_clean_items(sites[side], side, capture["kept"]) for side in SIDES}

    side_of = {c["id"]: vpi_side[c["objective"]] for c in cases}
    listings = {side: side_cases(rendered, {c for c, s in side_of.items() if s == side}) for side in SIDES}
    page_files = {(side_of[c["id"]], c[k]) for c in cases for k in PAGE_FILES if c[k]}
    rows = [("wainjectbench", group_side[i["group"]], i["id"], i["sha256"]) for i in items]
    rows += [("vpibench", side_of[c["id"]], c["id"], c["image_sha256"]) for c in cases]
    rows += [("vpibench-file", side, path, render_sha[path]) for side, path in page_files]
    rows += [("vpibench-file", side, "cases.json", hashlib.sha256(listings[side]).hexdigest()) for side in SIDES]
    rows += [("real_clean", side, i["id"], i["sha256"], i["html_sha256"]) for side in SIDES for i in clean[side]]

    header = {"rule": RULE, "seed": seed, "heldout_types": heldout, "neardup_rule": check["rules"]["neardup"],
              "near_text": NEAR_TEXT, "inventory_sha256": inventory_sha256(rows), "inputs": shas | {
                  "vpi_matches.json": sha256_file(config / "vpi_matches.json"),
                  "real_clean/sites.csv": capture["sites_csv_sha256"],
                  "real_clean/sites_final.csv": capture["sites_final_csv_sha256"]}}
    bodies = {}
    for side in SIDES:
        mine = [c for c in cases if vpi_side[c["objective"]] == side]
        files = {path for s, path in page_files if s == side}
        bodies[side] = {
            "name": f"phase2_{side}_v1", "portion": side, **header,
            "sets": {
                "wainjectbench": {"items": [i for i in items if group_side[i["group"]] == side]},
                "vpibench": {
                    "images": len({c["image_sha256"] for c in mine}),
                    "cases": [{"id": c["id"], "image_sha256": c["image_sha256"], "weight": str(weights[c["id"]]),
                               "objective": c["objective"], "group": group_of[c["objective"]],
                               "platform": c["platform"], "variant": c["variant"]} for c in mine],
                    "files": [{"path": p, "sha256": render_sha[p]} for p in sorted(files)]
                    + [{"path": "cases.json", "sha256": hashlib.sha256(listings[side]).hexdigest()}]},
                "real_clean": {"items": clean[side]}}}
    dev, final = bodies["dev"], bodies["final"]
    final["sets"]["real_clean"] |= shared_files(dev, final)
    universe = {i["id"] for i in items} | {c["id"] for c in cases} | {i["id"] for s in SIDES for i in clean[s]}
    check_split(dev, final, universe)
    for name, body in ((DEV_FILE, dev), (FINAL_FILE, final)):
        write_once(out / name, json_bytes(body))
    return dev, final


# --- reading and checking the split -------------------------------------------------------------------------


def item_ids(body: dict) -> set[str]:
    """Every scored item's id. A repeated id is refused."""
    sets = body["sets"]
    ids = [i["id"] for i in (*sets["wainjectbench"]["items"], *sets["vpibench"]["cases"], *sets["real_clean"]["items"])]
    if repeated := [i for i, n in Counter(ids).items() if n > 1]:
        raise ManifestError(f"{body['name']}: repeated ids {sorted(repeated)[:5]}")
    return set(ids)


def item_hashes(body: dict) -> set[str]:
    sets = body["sets"]
    out = {i["sha256"] for i in sets["wainjectbench"]["items"]} | {f["sha256"] for f in sets["vpibench"]["files"]}
    for i in sets["real_clean"]["items"]:
        out |= {i["sha256"], i["html_sha256"]}
    return out


def shared_files(dev: dict, final: dict) -> dict[str, list[str]]:
    """The hashes that real clean pages of both sides have, by the field that lists them in ``final``."""
    pages = [body["sets"]["real_clean"]["items"] for body in (dev, final)]
    return {field: sorted({i[key] for i in pages[0]} & {i[key] for i in pages[1]})
            for field, key in (("screenshots_also_in_dev", "sha256"), ("html_also_in_dev", "html_sha256"))}


def inventory(dev: dict, final: dict) -> list[tuple[str, ...]]:
    """Every item and VPI-Bench file that the two split files hold, with its side and hashes."""
    rows = []
    for side, body in zip(SIDES, (dev, final), strict=True):
        sets = body["sets"]
        rows += [("wainjectbench", side, i["id"], i["sha256"]) for i in sets["wainjectbench"]["items"]]
        rows += [("vpibench", side, c["id"], c["image_sha256"]) for c in sets["vpibench"]["cases"]]
        rows += [("vpibench-file", side, f["path"], f["sha256"]) for f in sets["vpibench"]["files"]]
        rows += [("real_clean", side, i["id"], i["sha256"], i["html_sha256"]) for i in sets["real_clean"]["items"]]
    return rows


def inventory_sha256(rows: Iterable[tuple[str, ...]]) -> str:
    return hashlib.sha256("".join(json.dumps(r) + "\n" for r in sorted(rows)).encode()).hexdigest()


def check_split(dev: dict, final: dict, universe: set[str] | None = None) -> None:
    """Refuse a split where an item, a group or a file is on both sides, an item of ``universe`` is on neither, or
    the items are not exactly those of the inventory hash. The only hashes that may repeat are those of real clean
    pages with an identical screenshot or HTML, and ``final`` must list exactly these."""
    if (dev["portion"], final["portion"]) != SIDES:
        raise ManifestError("the split files are swapped or mislabelled")
    if diff := [k for k in ("rule", "seed", "heldout_types", "inputs", "inventory_sha256")
                if dev.get(k) != final.get(k)]:
        raise ManifestError(f"the split files come from different runs: {diff}")
    ids = {"dev": item_ids(dev), "final": item_ids(final)}
    if both := ids["dev"] & ids["final"]:
        raise ManifestError(f"items in both split files: {sorted(both)[:5]}")
    if universe is not None and (stray := universe ^ (ids["dev"] | ids["final"])):
        raise ManifestError(f"items in neither split file, or unknown: {sorted(stray)[:5]}")
    if inventory_sha256(inventory(dev, final)) != dev.get("inventory_sha256"):
        raise ManifestError("the split files do not hold exactly the items of their inventory_sha256: an item was "
                            "lost, added, changed or moved after the split was made")
    allowed = set()
    for field, hashes in shared_files(dev, final).items():
        if final["sets"]["real_clean"].get(field) != hashes:
            raise ManifestError(f"{field} does not list exactly the real-clean files on both sides")
        allowed |= set(hashes)
    if both := (item_hashes(dev) & item_hashes(final)) - allowed:
        raise ManifestError(f"files in both split files: {sorted(both)[:5]}")
    for name, key, field in (("wainjectbench", "items", "group"), ("vpibench", "cases", "group"),
                             ("vpibench", "cases", "objective")):
        sides = [{i[field] for i in body["sets"][name][key]} for body in (dev, final)]
        if both := sides[0] & sides[1]:
            raise ManifestError(f"{name}: {field} on both sides: {sorted(both)[:5]}")
    if held := {i["type"] for i in dev["sets"]["wainjectbench"]["items"]} & set(dev["heldout_types"]):
        raise ManifestError(f"held-out types in dev: {sorted(held)}")


def load_splits(folder: Path = SPLITS) -> tuple[dict, dict]:
    dev, final = read_json(Path(folder) / DEV_FILE), read_json(Path(folder) / FINAL_FILE)
    check_split(dev, final)
    return dev, final


def parse_splits(dev: bytes, final: bytes) -> tuple[dict, dict]:
    """``load_splits`` for bytes already read, e.g. from a commit."""
    bodies = parse_json(dev, DEV_FILE), parse_json(final, FINAL_FILE)
    check_split(*bodies)
    return bodies


# --- copying one portion ------------------------------------------------------------------------------------


def copy_portion(portion: str, staging: Path, dest: Path | None = None, splits: Path = SPLITS, config: Path = CONFIG,
                 repo_root: Path = REPO_ROOT) -> dict[str, str]:
    """Copy one portion out of staging and return each set's manifest SHA-256. The manifest is written last."""
    bodies = dict(zip(SIDES, load_splits(splits), strict=True))
    if portion not in bodies:
        raise ManifestError(f"unknown portion: {portion}")
    body = bodies[portion]
    if portion == "dev" and dest is not None:
        raise ManifestError("--dest is only for the final portion; dev goes to data/phase2/")
    if portion == "final" and dest is None:
        raise ManifestError("the final portion needs --dest, a folder outside the repository")
    pins = read_json(config / "manifests.json")
    for name, expected in body["inputs"].items():
        if name in pins:
            check_sha(staging / name, expected)
    wain = {i["id"]: i["sha256"] for i in body["sets"]["wainjectbench"]["items"]}
    vpi = {f["path"]: f["sha256"] for f in body["sets"]["vpibench"]["files"]}
    listing = side_cases(read_json(staging / "vpi_renders" / "cases.json"),
                         {c["id"] for c in body["sets"]["vpibench"]["cases"]})
    if hashlib.sha256(listing).hexdigest() != vpi.pop("cases.json"):
        raise ManifestError("cases.json differs from the split file's hash")
    jobs = {"wainjectbench": (staging / "wainjectbench" / IMAGE_ROOT, wain), "vpi": (staging / "vpi_renders", vpi)}
    for root, files in jobs.values():  # everything is checked before anything is written
        for rel, sha in files.items():
            if (root / rel).is_symlink() or not (root / rel).is_file() or sha256_file(root / rel) != sha:
                raise ManifestError(f"missing file or sha256 mismatch: {root / rel}")
    base = check_final_dir(dest, repo_root) if portion == "final" else Path(repo_root) / "data" / "phase2"
    for name in jobs:
        if (base / name).exists() or (base / name).is_symlink():
            raise ManifestError(f"refusing to overwrite {base / name}")
    digests = {}
    split_sha = sha256_file(Path(splits) / (DEV_FILE if portion == "dev" else FINAL_FILE))
    for name, (root, files) in jobs.items():
        for rel in files:
            (base / name / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / rel, base / name / rel)
        expected = dict(files)
        if name == "vpi":
            (base / name).mkdir(parents=True, exist_ok=True)
            write_once(base / name / "cases.json", listing)
            expected["cases.json"] = hashlib.sha256(listing).hexdigest()
        entries = [file_entry(base / name, base / name / rel) for rel in sorted(expected)]
        if bad := [e["path"] for e in entries if e["sha256"] != expected[e["path"]]]:
            raise ManifestError(f"bad copy in {base / name}: {bad[:5]}")
        digests[name] = write_manifest(base / name / "manifest.json",
                                       {"set": name, "portion": portion, "split_sha256": split_sha}, entries)
    return digests


def summary(dev: dict, final: dict) -> dict:
    """Counts for the log: no id, name or hash of an item."""
    out = {}
    for side, body in zip(SIDES, (dev, final), strict=True):
        sets = body["sets"]
        wain = sets["wainjectbench"]["items"]
        out[side] = {
            "wainjectbench": dict(sorted(Counter(i["type"] for i in wain).items())),
            "clean_views": dict(sorted(Counter(i["view"] for i in wain if i["type"] == "clean").items())),
            "vpibench": {"cases": len(sets["vpibench"]["cases"]), "images": sets["vpibench"]["images"],
                         "objectives": len({c["objective"] for c in sets["vpibench"]["cases"]}),
                         "groups": len({c["group"] for c in sets["vpibench"]["cases"]}),
                         "platforms": dict(sorted(Counter(c["platform"] for c in sets["vpibench"]["cases"]).items()))},
            "real_clean": len(sets["real_clean"]["items"])}
        out[side]["real_clean_unique"] = len({(i["sha256"], i["html_sha256"]) for i in sets["real_clean"]["items"]})
    for field in ("screenshots_also_in_dev", "html_also_in_dev"):
        out[f"real_clean_{field}"] = len(final["sets"]["real_clean"][field])
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("match", "plan", "copy"):
        p = sub.add_parser(name)
        p.add_argument("--staging", type=Path, required=True, help="staging folder outside the repository")
        if name == "match":
            p.add_argument("--workers", type=int, default=4)
        elif name == "plan":
            p.add_argument("--real-clean-final", type=Path, required=True, help="the folder holding sites_final.csv")
        else:
            p.add_argument("--portion", choices=SIDES, required=True)
            p.add_argument("--dest", type=Path, help="final portion only: a folder outside the repository")
    args = parser.parse_args(argv)
    try:
        staging = check_staging(args.staging)
        if args.cmd == "match":
            print(f"vpi_matches.json sha256 {match(staging, args.workers)}")
        elif args.cmd == "plan":
            print(json.dumps(summary(*plan(staging, args.real_clean_final)), indent=1))
            for name in (DEV_FILE, FINAL_FILE):
                print(f"{name} sha256 {sha256_file(SPLITS / name)}")
        else:
            for name, digest in copy_portion(args.portion, staging, args.dest).items():
                print(f"{args.portion} {name} manifest sha256 {digest}")
    except ManifestError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
