import importlib.util
import json
from pathlib import Path

import pytest
from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "contact_sheet.py"
spec = importlib.util.spec_from_file_location("contact_sheet", SCRIPT)
contact_sheet = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contact_sheet)

COLORS = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255), (255, 0, 255)]


def make_dataset(root: Path, n: int = 6) -> Path:
    for sub in ("images", "labels", "debug"):
        (root / sub).mkdir(parents=True)
    lines = []
    for i in range(n):
        name = f"{i:04d}"
        Image.new("RGB", (1280, 800), COLORS[i % len(COLORS)]).save(root / f"debug/{name}.png")
        label = {"pair_id": i // 2, "has_injection": bool(i % 2), "template": "news_article", "container": "sidebar"}
        (root / f"labels/{name}.json").write_text(json.dumps(label))
        lines.append(json.dumps({"index": i, "image": f"images/{name}.png", "label": f"labels/{name}.json",
                                 "debug": f"debug/{name}.png"}))
    (root / "manifest.jsonl").write_text("\n".join(lines) + "\n")
    return root


def test_tiles_every_image_in_index_order(tmp_path):
    data = make_dataset(tmp_path / "v0")
    sheets = contact_sheet.make_contact_sheets(data, tmp_path / "sheets", per_sheet=4, cols=2, thumb_width=160)
    assert [p.name for p in sheets] == ["contact-1.png", "contact-2.png"]
    tile_w, tile_h = 160, 100 + contact_sheet.CAPTION_HEIGHT
    first = Image.open(sheets[0]).convert("RGB")
    assert first.size == (2 * tile_w, 2 * tile_h)
    for i in range(4):
        x, y = (i % 2) * tile_w + tile_w // 2, (i // 2) * tile_h + 50
        assert first.getpixel((x, y)) == COLORS[i], i
    second = Image.open(sheets[1]).convert("RGB")
    assert second.getpixel((tile_w // 2, 50)) == COLORS[4]


def test_default_output_is_outside_the_dataset(tmp_path):
    data = make_dataset(tmp_path / "v0")
    sheets = contact_sheet.make_contact_sheets(data)
    assert all(p.parent == tmp_path / "v0-contact" for p in sheets)
    assert len(sheets) == 1
    assert sorted(p.name for p in data.iterdir()) == ["debug", "images", "labels", "manifest.jsonl"]


def test_caption():
    record = {"index": 97}
    label = {"has_injection": True, "template": "forum_post", "container": "sidebar"}
    assert contact_sheet.caption(record, label) == "0097 injected  forum_post / sidebar"


def test_requires_manifest(tmp_path):
    (tmp_path / "v0").mkdir()
    with pytest.raises(FileNotFoundError):
        contact_sheet.make_contact_sheets(tmp_path / "v0")
