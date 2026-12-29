from __future__ import annotations

import re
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


def test_javascript_element_references_exist_in_page():
    parser = parse_page()
    html_ids = set(parser.ids)
    source = (WEB / "app.js").read_text(encoding="utf-8")
    referenced_ids = set(re.findall(r'\$\("([^"]+)"\)', source))
    missing = sorted(referenced_ids - html_ids)
    assert not missing, f"JavaScript references missing HTML IDs: {missing}"


def test_local_web_assets_exist():
    parser = parse_page()
    missing = [asset for asset in parser.assets if not (WEB / asset).is_file()]
    assert not missing, f"Missing local website assets: {missing}"


def test_page_uses_external_event_listeners_not_inline_handlers():
    parser = parse_page()
    assert not parser.inline_handlers


def test_chat_client_keeps_model_output_as_text():
    source = (WEB / "app.js").read_text(encoding="utf-8")
    assert 'pending.querySelector(".bubble").textContent = answer' in source
    assert "innerHTML" not in source

def test_connection_settings_are_keyboard_submittable():
    source = (WEB / "index.html").read_text(encoding="utf-8")
    script = (WEB / "app.js").read_text(encoding="utf-8")
    assert '<section class="settings-panel hidden" id="settings-panel"' in source
    assert 'id="use-remote"' in source
    assert 'id="use-local"' in source
    assert 'id="clear-history"' in source
    assert 'id="clear-model"' in source
    assert 'addEventListener("click", useRemoteMode)' in script
    assert 'event.key === "Escape"' in script

def test_mobile_layout_exposes_new_conversation_control():
    source = (WEB / "index.html").read_text(encoding="utf-8")
    script = (WEB / "app.js").read_text(encoding="utf-8")
    assert 'id="mobile-new-chat"' in source
    assert '$("mobile-new-chat").addEventListener("click", resetConversation)' in script


def test_new_conversation_cancels_in_flight_generation():
    source = (WEB / "app.js").read_text(encoding="utf-8")
    assert "activeController.abort()" in source
    assert "if (chatController === controller)" in source


def test_local_inference_is_default_and_remote_token_is_not_persisted():
    source = (WEB / "app.js").read_text(encoding="utf-8")
    page = (WEB / "index.html").read_text(encoding="utf-8")
    assert 'let mode = "local"' in source
    assert 'Authorization: "Bearer " + apiToken' in source
    assert 'localStorage.setItem("rid-gpt-personal-endpoint", apiBase)' in source
    assert 'localStorage.setItem("rid-gpt-personal-token"' not in source
    assert "Connect personal endpoint" in page
    assert "A unique URL is not authentication" in page
    assert "Local browser inference" in page


def test_webgpu_and_offline_shell_are_explicit_assets():
    page = (WEB / "index.html").read_text(encoding="utf-8")
    app = (WEB / "app.js").read_text(encoding="utf-8")
    assert '<script src="./webgpu.js"></script>' in page
    assert 'navigator.serviceWorker.register("./sw.js")' in app
    assert (WEB / "sw.js").is_file()
