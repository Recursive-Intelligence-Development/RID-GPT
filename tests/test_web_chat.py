import json

import pytest

from rid_gpt.chat import RIDChatbot
from rid_gpt.web_search import (
    TavilySearchProvider,
    WebSearchConfigurationError,
    WebSearchError,
)


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


def fake_opener(request, timeout):
    assert request.full_url == "https://api.tavily.com/search"
    assert timeout == 3.0
    payload = json.loads(request.data.decode("utf-8"))
    assert payload["query"] == "RIDPy tool calling"
    assert payload["max_results"] == 2
    return FakeResponse({
        "results": [
            {
                "title": "RIDPy documentation",
                "url": "https://example.org/ridpy",
                "content": "RIDPy provides native AI model development capabilities.",
                "score": 0.9,
            },
            {
                "title": "RID framework",
                "url": "https://example.org/rid",
                "content": "RID is an AI development framework.",
            },
        ]
    })


def test_tavily_provider_parses_and_bounds_results():
    provider = TavilySearchProvider("test-key", timeout=3, opener=fake_opener)
    results = provider.search("RIDPy tool calling", max_results=2)
    assert len(results) == 2
    assert results[0].title == "RIDPy documentation"
    assert results[0].url == "https://example.org/ridpy"
    assert results[0].score == 0.9


def test_provider_requires_api_key(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    provider = TavilySearchProvider()
    with pytest.raises(WebSearchConfigurationError):
        provider.search("RIDPy")


def test_provider_rejects_invalid_queries():
    provider = TavilySearchProvider("test-key", opener=fake_opener)
    with pytest.raises(ValueError):
        provider.search(" ")
    with pytest.raises(ValueError):
        provider.search("RIDPy", max_results=6)


def test_chatbot_returns_retrieval_results_with_source_urls():
    provider = TavilySearchProvider("test-key", timeout=3, opener=fake_opener)
    chatbot = RIDChatbot(provider, max_results=2)
    response = chatbot.ask("RIDPy tool calling")
    assert response.model_generated is False
    assert "not yet synthesized" in response.answer
    assert len(response.sources) == 2
    assert response.sources[0].url == "https://example.org/ridpy"


def test_chatbot_rejects_empty_question():
    provider = TavilySearchProvider("test-key", timeout=3, opener=fake_opener)
    chatbot = RIDChatbot(provider)
    with pytest.raises(ValueError):
        chatbot.ask(" ")
