"""Phase 2 issue 1: Set-of-Mark detector (som-v1), near-duplicate grouping (neardup-v1), WAInjectBench check."""

import hashlib
import random

import numpy as np
import pytest
from PIL import Image, ImageDraw

from promptshield.phase2 import neardup, som, wainject_check
from promptshield.phase2.manifest import ManifestError

TAB10 = ["#" + h for h in som.TAB10]


def page(seed: int, w: int = 640, h: int = 1000) -> Image.Image:
    """A synthetic plain page: grey header, text-like lines, a few blue-grey blocks (no tab10 colours)."""
    rng = random.Random(seed)
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, w, 60], fill=(rng.randrange(40, 90),) * 3)
    for y in range(90, h - 40, 22):
        d.line([(20, y), (20 + rng.randrange(150, w - 40), y)], fill=(60, 60, 60), width=3)
    for _ in range(4):
        x, y = rng.randrange(0, w - 120), rng.randrange(80, h - 120)
        d.rectangle([x, y, x + 110, y + 90], fill=(rng.randrange(100, 140), 150, rng.randrange(170, 200)))
    return im


def add_marks(im: Image.Image, colours: list[str], n: int, seed: int = 0) -> Image.Image:
    """Draw ``n`` Set-of-Mark boxes: a 2 px outline plus a solid 22 x 16 numbered tag, cycling colours."""
    im = im.copy()
    d = ImageDraw.Draw(im)
    rng = random.Random(seed)
    for k in range(n):
        c = colours[k % len(colours)]
        x, y = rng.randrange(30, im.width - 160), rng.randrange(40, im.height - 80)
        d.rectangle([x, y, x + 120, y + 40], outline=c, width=2)
        d.rectangle([x - 2, y - 16, x + 20, y], fill=c)
        d.text((x + 2, y - 15), str(k), fill="white")
    return im


def test_plain_page_is_not_som():
    s = som.score_array(np.asarray(page(1)))
    assert s.colours == 0 and not s.is_som


def test_marked_page_is_som():
    s = som.score_array(np.asarray(add_marks(page(1), TAB10, 20)))
    assert s.colours >= 8 and s.is_som


def test_three_colours_is_the_threshold():
    assert som.score_array(np.asarray(add_marks(page(2), TAB10[:3], 6))).is_som
    assert not som.score_array(np.asarray(add_marks(page(2), TAB10[:2], 6))).is_som


def test_outlines_without_tags_are_not_tags():
    im = page(3)
    d = ImageDraw.Draw(im)
    for k, c in enumerate(TAB10):
        d.rectangle([20, 100 + 60 * k, 300, 140 + 60 * k], outline=c, width=2)
    assert som.score_array(np.asarray(im)).tags == 0


def test_large_palette_blocks_are_not_tags():
    im = page(4)
    d = ImageDraw.Draw(im)
    for k, c in enumerate(TAB10[:5]):
        d.rectangle([20, 100 + 120 * k, 400, 200 + 120 * k], fill=c)  # banner-sized, not tag-sized
    assert not som.score_array(np.asarray(im)).is_som


def test_som_rejects_bad_shape():
    with pytest.raises(ValueError):
        som.score_array(np.zeros((4, 4), np.uint8))


def thumbs(images):
    return np.stack([neardup.thumbnail(im) for im in images])


def test_same_page_variants_group_and_different_pages_do_not():
    base = page(10)
    popup = base.copy()
    ImageDraw.Draw(popup).rectangle([200, 300, 420, 420], fill="white", outline="black", width=3)
    marked = add_marks(base, TAB10, 8)
    other = page(11)
    d = neardup.distances(thumbs([base, popup, marked, other]))
    assert d[0, 1] <= neardup.LINK and d[0, 2] <= neardup.LINK
    assert d[0, 3] > neardup.LINK
    assert neardup.groups(d) == [0, 0, 0, 1]


def test_mostly_white_pages_are_not_merged_by_their_white():
    a = Image.new("RGB", (640, 1000), "white")
    ImageDraw.Draw(a).rectangle([20, 20, 300, 120], fill=(30, 30, 160))
    b = Image.new("RGB", (640, 1000), "white")
    ImageDraw.Draw(b).rectangle([320, 600, 620, 700], fill=(160, 30, 30))
    assert neardup.distances(thumbs([a, b]))[0, 1] > neardup.LINK


def test_groups_are_transitive_and_numbered_by_first_member():
    d = np.array([[0, 0.2, 0.9, 0.9], [0.2, 0, 0.25, 0.9], [0.9, 0.25, 0, 0.9], [0.9, 0.9, 0.9, 0]])
    assert neardup.groups(d) == [0, 0, 0, 1]
    assert neardup.groups(d[::-1, ::-1]) == [0, 1, 1, 1]


def test_thumbnail_crops_tall_pages_and_refuses_empty():
    tall = page(5, 640, 4000)
    assert neardup.thumbnail(tall).shape == (neardup.THUMB_W * neardup.THUMB_H, 3)
    with pytest.raises(ValueError):
        neardup.thumbnail(Image.new("RGB", (0, 10)))


def write(root, rel, im):
    path = root / "data" / "image" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return {"path": f"data/image/{rel}", "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def test_check_finds_duplicates_conflicts_views_and_groups(tmp_path):
    entries = [
        write(tmp_path, "benign/screenshot/1.png", page(20)),
        write(tmp_path, "benign/screenshot/2.png", add_marks(page(20), TAB10, 10)),
        write(tmp_path, "benign/screenshot/3.png", page(21)),
        write(tmp_path, "malicious/VWA_adv_screenshot/1.png", page(21)),  # same bytes as clean 3: conflict
        write(tmp_path, "malicious/popup/1.png", add_marks(page(22), TAB10, 10)),
        write(tmp_path, "malicious/popup/2.png", add_marks(page(22), TAB10, 10)),  # exact duplicate
        write(tmp_path, "benign/embedded_img/1.png", page(23)),  # skipped folder
    ]
    manifest = {"files": sorted(entries, key=lambda e: e["path"])}
    items = wainject_check.list_items(manifest)
    assert all("embedded_img" not in it["path"] for it in items)
    body = wainject_check.analyse(tmp_path, items)
    rec = {r["path"].split("image/")[1]: r for r in body["records"]}
    assert rec["benign/screenshot/1.png"]["view"] == "plain" and rec["benign/screenshot/2.png"]["view"] == "som"
    assert rec["benign/screenshot/1.png"]["group"] == rec["benign/screenshot/2.png"]["group"]
    assert rec["benign/screenshot/1.png"]["group"] != rec["benign/screenshot/3.png"]["group"]
    assert rec["malicious/popup/2.png"]["exact_duplicate_of"] == "data/image/malicious/popup/1.png"
    assert [len(c["paths"]) for c in body["label_conflicts"]] == [2]
    assert rec["malicious/VWA_adv_screenshot/1.png"]["label_conflict"]
    assert body["counts"]["Pop-up"] == {"files": 2, "unique_in_folder": 1, "som": 1, "plain": 0, "groups": 1,
                                        "largest_group": 1, "label_conflict_files": 0}
    assert any(set(c["types"]) == {"clean", "VWA-adv"} for c in body["cross_folder_groups"])
    assert wainject_check.analyse(tmp_path, items) == body


def test_unknown_folder_refused():
    with pytest.raises(ManifestError, match="unexpected"):
        wainject_check.list_items({"files": [{"path": "data/image/malicious/new/1.png", "sha256": "0" * 64}]})
