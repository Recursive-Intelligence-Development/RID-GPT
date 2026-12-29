"""Internet search integration for RID-GPT using the Tavily Search API."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from rid_v3.tools import ToolRegistry, ToolSpec


class WebSearchError(RuntimeError):
    """Raised when the configured web-search provider cannot return results."""


class WebSearchConfigurationError(WebSearchError):
    """Raised when required web-search configuration is missing or invalid."""


@dataclass(frozen=True)
class WebSearchResult:
    title: str
    url: str
    snippet: str
    score: float | None = None
    published_date: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "url": self.url,
            "snippet": self.snippet,
            "score": self.score,
            "published_date": self.published_date,
        }


class TavilySearchProvider:
    """Small standard-library-only client for Tavily's web search endpoint."""

    endpoint = "https://api.tavily.com/search"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        timeout: float = 12.0,
        opener: Callable[..., Any] = urlopen,
    ) -> None:
        self.api_key = api_key or os.environ.get("TAVILY_API_KEY")
        if self.api_key is not None and (not isinstance(self.api_key, str) or not self.api_key.strip()):
            raise WebSearchConfigurationError("api_key must be a non-empty string")
        if type(timeout) not in (int, float) or timeout <= 0:
            raise ValueError("timeout must be a positive number")
        self.timeout = float(timeout)
        self._opener = opener

    def search(self, query: str, *, max_results: int = 5) -> list[WebSearchResult]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if len(query) > 400:
            raise ValueError("query must be at most 400 characters")
        if type(max_results) is not int or not 1 <= max_results <= 5:
            raise ValueError("max_results must be an integer from 1 to 5")
        if not self.api_key:
            raise WebSearchConfigurationError(
                "TAVILY_API_KEY is not configured. Set it in the runtime environment."
            )

        body = json.dumps({
            "api_key": self.api_key,
            "query": query.strip(),
            "search_depth": "basic",
            "max_results": max_results,
            "include_answer": False,
            "include_raw_content": False,
        }).encode("utf-8")
        request = Request(
            self.endpoint,
            data=body,
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
                "User-Agent": "RID-GPT/0.1",
            },
            method="POST",
        )
        try:
            with self._opener(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            raise WebSearchError(f"web search provider returned HTTP {exc.code}") from exc
        except URLError as exc:
            raise WebSearchError(f"web search request failed: {exc.reason}") from exc
        except (TimeoutError, OSError) as exc:
            raise WebSearchError(f"web search request failed: {exc}") from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise WebSearchError("web search provider returned invalid JSON") from exc

        raw_results = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(raw_results, list):
            raise WebSearchError("web search provider response has no results list")

        results = []
        for item in raw_results[:max_results]:
            if not isinstance(item, dict):
                continue
            title = item.get("title")
            url = item.get("url")
            content = item.get("content")
            if not all(isinstance(value, str) and value for value in (title, url, content)):
                continue
            parsed_url = urlsplit(url)
            if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
                continue
            score = item.get("score")
            if type(score) not in (int, float) or (type(score) is float and not __import__("math").isfinite(score)):
                score = None
            published = item.get("published_date")
            results.append(WebSearchResult(
                title=title[:300],
                url=url[:2048],
                snippet=content[:1600],
                score=float(score) if score is not None else None,
                published_date=published[:80] if isinstance(published, str) else None,
            ))
        return results


def register_web_search_tool(
    registry: ToolRegistry,
    provider: TavilySearchProvider,
) -> None:
    """Register a bounded web-search function in a RIDPy ToolRegistry."""

    if not isinstance(registry, ToolRegistry):
        raise TypeError("registry must be a RIDPy ToolRegistry")
    if not isinstance(provider, TavilySearchProvider):
        raise TypeError("provider must be a TavilySearchProvider")

    def web_search(query: str, max_results: int = 5) -> dict[str, Any]:
        return {
            "results": [
                result.to_dict()
                for result in provider.search(query, max_results=max_results)
            ]
        }

    registry.register(ToolSpec(
        name="web_search",
        description="Search the public web for current information and return source snippets and URLs.",
        function=web_search,
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1, "maxLength": 400},
                "max_results": {"type": "integer", "minimum": 1, "maximum": 5},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    ))
