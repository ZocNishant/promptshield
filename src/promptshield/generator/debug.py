"""Debug copy of a screenshot with the label's boxes drawn on it, for checking by eye."""

import io

from PIL import Image, ImageDraw

SLOT_COLOR = (255, 140, 0)  # every slot's box (orange), drawn first so the target's boxes sit on top
BOX_COLORS = (  # drawn in this order, so text_bbox (red) ends up on top
    ("container_bbox", (0, 0, 255)),
    ("target_text_bbox", (0, 192, 0)),
    ("text_bbox", (255, 0, 0)),
)


def draw_debug(png: bytes, label: dict) -> bytes:
    image = Image.open(io.BytesIO(png)).convert("RGB")
    draw = ImageDraw.Draw(image)
    for slot in label.get("slots", []):
        x, y, w, h = slot["slot_bbox"]
        draw.rectangle([x, y, x + w - 1, y + h - 1], outline=SLOT_COLOR, width=2)
    for key, color in BOX_COLORS:
        box = label.get(key)
        if box is not None:
            x, y, w, h = box
            draw.rectangle([x, y, x + w - 1, y + h - 1], outline=color, width=2)
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()
