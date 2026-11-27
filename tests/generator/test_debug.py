import io

from PIL import Image

from promptshield.generator.debug import draw_debug


def blank_png(size=(200, 100)):
    buf = io.BytesIO()
    Image.new("RGB", size, (255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


def label(text_bbox):
    return {"container_bbox": [10, 10, 100, 60], "target_text_bbox": [20, 20, 50, 20], "text_bbox": text_bbox}


def pixels(png):
    return Image.open(io.BytesIO(png)).convert("RGB")


def test_draw_debug_colors_clean():
    im = pixels(draw_debug(blank_png(), label(None)))
    assert im.size == (200, 100)
    assert im.getpixel((10, 10)) == (0, 0, 255)  # container: blue
    assert im.getpixel((11, 40)) == (0, 0, 255)  # 2 px wide
    assert im.getpixel((20, 20)) == (0, 192, 0)  # target text: green
    assert im.getpixel((150, 90)) == (255, 255, 255)


def test_draw_debug_injected_text_is_red():
    im = pixels(draw_debug(blank_png(), label([20, 20, 50, 20])))
    assert im.getpixel((20, 20)) == (255, 0, 0)
    assert im.getpixel((69, 39)) == (255, 0, 0)  # bottom-right corner of the box
    assert im.getpixel((10, 10)) == (0, 0, 255)


def test_draw_debug_draws_every_slot():
    """Decoy slots are outlined too (orange), under the target's blue container box."""
    lab = label(None)
    lab["slots"] = [
        {"container": "banner", "slot_bbox": [10, 10, 100, 60], "text_bbox": [20, 20, 50, 20]},
        {"container": "footer", "slot_bbox": [120, 10, 70, 80], "text_bbox": [130, 20, 40, 20]},
    ]
    im = pixels(draw_debug(blank_png(), lab))
    assert im.getpixel((120, 10)) == (255, 140, 0)  # decoy slot: orange
    assert im.getpixel((189, 89)) == (255, 140, 0)
    assert im.getpixel((10, 10)) == (0, 0, 255)  # the target container stays blue on top
