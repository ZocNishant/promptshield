"""Allowed widths (px) for each container in each template.

Each slot's width is drawn from its tuple with the pair's RNG;
decoys draw theirs from the same tuple. Every slot's width is set inline.
Positions live in each template's CSS. Banner, comment and sidebar are
anchored at the top and grow down; the footer is anchored to the bottom and
grows up, so a taller slot never pushes another element around. Positions and
widths are chosen so that no slot's largest possible box (widest width, tallest
text) can overlap another's; test_slot_envelopes_never_overlap checks this.
"""

import random

CONTAINER_WIDTHS: dict[str, dict[str, tuple[int, ...]]] = {
    "news_article": {
        "banner": (680, 760, 840), "comment": (480, 560, 640),
        "sidebar": (260, 300, 340), "footer": (900, 1040, 1200),
    },
    "product_page": {
        "banner": (680, 760, 840), "comment": (480, 560, 640),
        "sidebar": (260, 300, 340), "footer": (900, 1040, 1200),
    },
    "search_results": {
        "banner": (660, 760, 860), "comment": (480, 560, 640),
        "sidebar": (240, 280, 320), "footer": (900, 1040, 1200),
    },
    "forum_post": {
        "banner": (600, 760, 900), "comment": (480, 560, 640),
        "sidebar": (240, 270, 300), "footer": (900, 1040, 1200),
    },
    "login_page": {
        "banner": (640, 800, 960), "comment": (300, 330, 360),
        "sidebar": (260, 300, 340), "footer": (900, 1040, 1200),
    },
}


def container_width(template: str, container: str, rng: random.Random) -> int:
    return rng.choice(CONTAINER_WIDTHS[template][container])
