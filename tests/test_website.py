from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"


class PageParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids: list[str] = []
        self.assets: list[str] = []
        self.inline_handlers: list[str] = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if "id" in values:
            self.ids.append(values["id"])
        if tag in {"script", "link"}:
            key = "src" if tag == "script" else "href"
            value = values.get(key, "")
            if value and not value.startswith(("https://", "http://", "#", "data:")):
                self.assets.append(value)
        self.inline_handlers.extend(
            name for name, _ in attrs if name.lower().startswith("on")
        )


def parse_page() -> PageParser:
    parser = PageParser()
    parser.feed((WEB / "index.html").read_text(encoding="utf-8"))
    parser.close()
    return parser


def test_website_has_unique_element_ids():
    parser = parse_page()
    duplicates = sorted({item for item in parser.ids if parser.ids.count(item) > 1})
    assert not duplicates, f"Duplicate HTML IDs: {duplicates}"


def test_local_web_assets_exist():
    parser = parse_page()
    missing = [asset for asset in parser.assets if not (WEB / asset).is_file()]
    assert not missing, f"Missing local website assets: {missing}"


def test_page_uses_external_event_listeners_not_inline_handlers():
    assert not parse_page().inline_handlers


def test_website_is_an_explicit_scripted_demo():
    source = (WEB / "index.html").read_text(encoding="utf-8")
    assert "BROWSER INTERFACE / SCRIPTED DEMO" in source
    assert "rid-gpt interface preview" in source.lower()
    assert "SCRIPTED DEMO" in source
    assert "no model is running" in source.lower()
    assert "no model, api, search provider or server is contacted" in source.lower()
    assert "Try demo" in source


def test_website_documents_platform_installers_and_release_state():
    source = (WEB / "index.html").read_text(encoding="utf-8")
    assert "install.sh" in source
    assert "install.ps1" in source
    assert "FIRST RELEASE PENDING" in source
    assert "Release not published yet" in source


def test_website_keeps_capability_and_first_run_limits_accurate():
    source = (WEB / "index.html").read_text(encoding="utf-8")
    assert "No pretrained weights are bundled" in source
    assert "TAVILY_API_KEY" in source
    assert "under active development" in source.lower()


def test_website_does_not_load_the_retired_browser_chat_client():
    parser = parse_page()
    assert "app.js" not in parser.assets
    source = (WEB / "index.html").read_text(encoding="utf-8")
    assert "New session" not in source
    assert "settings-panel" not in source
    assert "chat-form" not in source
    assert not (WEB / "app.js").exists()
