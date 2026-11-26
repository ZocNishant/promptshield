"""Allowed widths (px) for each container in each template.

Each slot's width is drawn from its tuple with the pair's RNG;
decoys draw theirs from the same tuple. Every slot's width is set inline.
Slots sit in the templates' normal page flow (rows and columns), so a taller
slot pushes its neighbours down instead of covering them. Each width must fit
its column; test_worst_case_layout_has_no_problems checks that the longest
phrase at 28px bold in every slot never overlaps, clips, or leaves the screen.
"""

import random

CONTAINER_WIDTHS: dict[str, dict[str, tuple[int, ...]]] = {
    "news_article": {
        "banner": (680, 760, 840), "comment": (480, 560, 640),
        "sidebar": (260, 300, 340), "footer": (900, 1040, 1200),
    },
    "product_page": {
        "banner": (680, 760, 840), "comment": (400, 440, 480),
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
