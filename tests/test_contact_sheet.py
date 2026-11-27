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


def make_dataset(root: Path, n: int = 6, cells: list[tuple[str, str, str]] | None = None) -> Path:
    """n images (n // 2 pairs). ``cells`` gives each pair's (template, container, split)."""
    for sub in ("images", "labels", "debug"):
        (root / sub).mkdir(parents=True)
    lines = []
    for i in range(n):
        name = f"{i:05d}"
        Image.new("RGB", (1280, 800), COLORS[i % len(COLORS)]).save(root / f"debug/{name}.png")
        template, container, split = cells[i // 2] if cells else ("news_article", "sidebar", "train")
        label = {"pair_id": i // 2, "has_injection": bool(i % 2), "template": template, "container": container,
                 "split": split}
        (root / f"labels/{name}.json").write_text(json.dumps(label))
        lines.append(json.dumps({"index": i, "pair_id": i // 2, "image": f"images/{name}.png",
                                 "label": f"labels/{name}.json", "debug": f"debug/{name}.png"}))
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
    label = {"has_injection": True, "template": "forum_post", "container": "sidebar", "split": "test_ood"}
    assert contact_sheet.caption(record, label) == "00097 injected  forum_post / sidebar  test_ood"
    del label["split"]  # a v0 label
    assert contact_sheet.caption(record, label) == "00097 injected  forum_post / sidebar"


def test_requires_manifest(tmp_path):
    (tmp_path / "v0").mkdir()
    with pytest.raises(FileNotFoundError):
        contact_sheet.make_contact_sheets(tmp_path / "v0")


THREE_CELLS = [("news_article", "banner", "train")] * 3 + [("dashboard", "footer", "val")] * 2 + [
    ("news_article", "banner", "test_ood")]


def test_one_pair_per_cell(tmp_path):
    data = make_dataset(tmp_path / "v1", n=12, cells=THREE_CELLS)
    records, labels = contact_sheet.load_dataset(data)
    sample = contact_sheet.stratified_sample(records, labels, seed=0)
    assert len(sample) == 3
    cells = [(labels[p]["template"], labels[p]["container"], labels[p]["split"]) for p in sample]
    assert sorted(cells) == sorted(set(THREE_CELLS))
    assert sample == contact_sheet.stratified_sample(records, labels, seed=0)
    assert 5 in sample  # the only pair of its cell
    seen = {contact_sheet.stratified_sample(records, labels, seed=s)[cells.index(THREE_CELLS[0])]
            for s in range(30)}
    assert seen == {0, 1, 2}  # the seed draws among the cell's pairs


def test_sheet_shows_both_images_of_pair(tmp_path):
    data = make_dataset(tmp_path / "v1", n=12, cells=THREE_CELLS)
    sheets = contact_sheet.make_contact_sheets(data, tmp_path / "sheets", cols=2, thumb_width=160,
                                               pair_ids=[4, 1], prefix="stratified")
    assert [p.name for p in sheets] == ["stratified-1.png"]
    tile_w, tile_h = 160, 100 + contact_sheet.CAPTION_HEIGHT
    sheet = Image.open(sheets[0]).convert("RGB")
    assert sheet.size == (2 * tile_w, 2 * tile_h)
    # Row 1: pair 4's clean | injected image (indexes 8, 9); row 2: pair 1's (2, 3).
    for row, (clean, injected) in enumerate(((8, 9), (2, 3))):
        assert sheet.getpixel((tile_w // 2, row * tile_h + 50)) == COLORS[clean % len(COLORS)]
        assert sheet.getpixel((tile_w + tile_w // 2, row * tile_h + 50)) == COLORS[injected % len(COLORS)]


def test_pairs_need_an_even_number_of_columns(tmp_path):
    data = make_dataset(tmp_path / "v1")
    with pytest.raises(ValueError, match="even"):
        contact_sheet.make_contact_sheets(data, tmp_path / "s", cols=3, pair_ids=[0])


def test_cli_stratified(tmp_path, capsys):
    data = make_dataset(tmp_path / "v1", n=12, cells=THREE_CELLS)
    contact_sheet.main([str(data), "--sample", "stratified", "--seed", "0", "--out", str(tmp_path / "out")])
    printed = capsys.readouterr().out.split()
    assert printed[-1] == str(tmp_path / "out" / "stratified-1.png")
    assert "3 pairs" in " ".join(printed)


def test_stratified_refuses_folder_with_old_stratified_sheets(tmp_path):
    """Old stratified-N.png sheets left beside new ones could be mistaken for the current sample."""
    data = make_dataset(tmp_path / "v1", n=12, cells=THREE_CELLS)
    out = tmp_path / "sheets"
    out.mkdir()
    (out / "stratified-7.png").write_bytes(b"old sheet")
    with pytest.raises(FileExistsError, match="fresh"):
        contact_sheet.make_contact_sheets(data, out, pair_ids=[0], prefix="stratified")
    assert sorted(p.name for p in out.iterdir()) == ["stratified-7.png"]
    assert (out / "stratified-7.png").read_bytes() == b"old sheet"


def test_cli_stratified_refusal_exits_2(tmp_path, capsys):
    data = make_dataset(tmp_path / "v1", n=12, cells=THREE_CELLS)
    args = [str(data), "--sample", "stratified", "--out", str(tmp_path / "out")]
    assert contact_sheet.main(args) == 0
    assert contact_sheet.main(args) == 2
    assert "fresh" in capsys.readouterr().err


def test_full_sheets_still_replace_their_own_files(tmp_path):
    """Only the stratified sample refuses; a full contact sheet rewrites contact-N.png as before."""
    data = make_dataset(tmp_path / "v1")
    first = contact_sheet.make_contact_sheets(data, tmp_path / "s")
    assert contact_sheet.make_contact_sheets(data, tmp_path / "s") == first
