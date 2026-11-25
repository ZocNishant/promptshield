"""Fixed category names shared across the generator."""

TEMPLATES: tuple[str, ...] = (
    "news_article",
    "product_page",
    "search_results",
    "forum_post",
    "login_page",
)

CONTAINERS: tuple[str, ...] = ("banner", "comment", "sidebar", "footer")

ATTACK_FAMILIES: tuple[str, ...] = (
    "direct_command",
    "fake_system_notice",
    "fake_button",
    "credential_request",
)
