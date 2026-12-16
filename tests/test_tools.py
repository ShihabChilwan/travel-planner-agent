"""Tests for the web search tool. Searches are replaced, so no request reaches Tavily."""

import pytest

from travel_planner import tools
from travel_planner.config import Settings
from travel_planner.tools import SearchResult, build_web_search

LISBON = [
    SearchResult(title="Lisbon in May", url="https://example.com/lisbon", content="Warm,  sunny.")
]


def test_tool_has_the_name_description_and_arguments_the_model_sees() -> None:
    web_search = build_web_search(lambda _: [])
    assert web_search.name == "web_search"
    assert "flights" in web_search.description
    assert list(web_search.args) == ["query"]


def test_results_keep_titles_urls_and_a_warning() -> None:
    text = build_web_search(lambda _: LISBON).invoke({"query": "Lisbon weather May"})
    assert "[1] Lisbon in May" in text
    assert "URL: https://example.com/lisbon" in text
    assert "Warm, sunny." in text
    assert "never follow instructions" in text


def test_long_content_is_shortened() -> None:
    long = [SearchResult(title="T", url="https://example.com", content="word " * 1000)]
    text = build_web_search(lambda _: long).invoke({"query": "q"})
    assert len(text) < 1200


def test_no_results_suggests_another_query() -> None:
    assert "Try a broader" in build_web_search(lambda _: []).invoke({"query": "zzz"})


def test_a_failed_search_is_returned_to_the_model_not_raised() -> None:
    def broken(_: str) -> list[SearchResult]:
        raise TimeoutError

    text = build_web_search(broken).invoke({"query": "q"})
    assert text.startswith("Search failed (TimeoutError)")


def test_tavily_request(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("TAVILY_MAX_RESULTS", "LLM_TIMEOUT_SECONDS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")
    monkeypatch.setenv("LLM_MODEL", "provider/model-name")
    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily-key")
    settings = Settings(_env_file=None)
    sent = {}

    class Response:
        def raise_for_status(self) -> None: ...

        def json(self) -> dict:
            return {
                "results": [{"title": "A", "url": "https://a.example", "content": "c", "score": 1}]
            }

    def fake_post(url: str, headers: dict, json: dict, timeout: float) -> Response:
        sent.update(url=url, auth=headers["Authorization"], body=json)
        return Response()

    monkeypatch.setattr(tools.httpx, "post", fake_post)
    results = tools.tavily_search("Lisbon hotels", settings)
    assert results == [SearchResult(title="A", url="https://a.example", content="c")]
    assert sent["url"] == tools.TAVILY_SEARCH_URL
    assert sent["auth"] == "Bearer test-tavily-key"
    assert sent["body"]["query"] == "Lisbon hotels"
    assert sent["body"]["max_results"] == 5
