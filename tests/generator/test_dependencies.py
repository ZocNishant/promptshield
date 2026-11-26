def test_generator_dependencies_import():
    import jinja2  # noqa: F401
    import PIL  # noqa: F401
    from playwright.sync_api import sync_playwright  # noqa: F401
