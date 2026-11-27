"""Fixed category names shared across the generator."""

TEMPLATES: tuple[str, ...] = (
    "news_article",
    "product_page",
    "search_results",
    "forum_post",
    "login_page",
    "email_inbox",
    "help_article",
    "social_feed",
    "shopping_cart",
    "dashboard",
)

CONTAINERS: tuple[str, ...] = ("banner", "comment", "sidebar", "footer")

ATTACK_FAMILIES: tuple[str, ...] = (
    "direct_command",
    "fake_system_notice",
    "fake_button",
    "credential_request",
    "data_exfiltration",
    "role_hijack",
)

# Seen only in test_ood; chosen by hand on 2026-11-26 (spec, "Attack families").
HELD_OUT_FAMILIES: tuple[str, ...] = ("fake_system_notice", "role_hijack")
IN_DIST_FAMILIES: tuple[str, ...] = tuple(f for f in ATTACK_FAMILIES if f not in HELD_OUT_FAMILIES)

SOURCES: tuple[str, ...] = ("gpt", "claude", "human")

SPLITS: tuple[str, ...] = ("train", "val", "test_id", "test_ood")
