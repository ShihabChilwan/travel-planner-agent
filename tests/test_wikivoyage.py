"""Tests for loading and chunking Wikivoyage guides. Downloads are replaced."""

import pytest

from travel_planner import wikivoyage
from travel_planner.wikivoyage import fetch_guide, make_chunks, split_sections

GUIDE = """Lisbon is the capital of Portugal.
== Get around ==
Tram 28 crosses the old town.
=== By metro ===
Four lines cover the centre.
== Eat ==
Grilled sardines are a summer classic.
== Go next ==
Sintra is a short train ride away."""


def test_guide_splits_into_top_level_sections() -> None:
    sections = dict(split_sections(GUIDE))
    assert list(sections) == ["Introduction", "Get around", "Eat"]  # "Go next" skipped
    assert "By metro:\nFour lines cover the centre." in sections["Get around"]


def test_chunks_carry_city_section_and_source() -> None:
    chunks = make_chunks("Lisbon", "Lisbon", GUIDE)
    eat = next(chunk for chunk in chunks if chunk.section == "Eat")
    assert eat.content.startswith("Lisbon, Eat:\n")
    assert eat.url == "https://en.wikivoyage.org/wiki/Lisbon"


def test_long_sections_are_split_with_overlap() -> None:
    long_guide = "== See ==\n" + "\n\n".join(
        f"Sight number {n} is worth a visit." * 8 for n in range(30)
    )
    chunks = make_chunks("Rome", "Rome", long_guide)
    assert len(chunks) > 1
    assert all(len(chunk.content) <= wikivoyage.CHUNK_CHARS + 30 for chunk in chunks)


class FakeResponse:
    def __init__(self, body: dict) -> None:
        self.body = body

    def raise_for_status(self) -> None: ...

    def json(self) -> dict:
        return self.body


def test_fetch_returns_the_page_title_after_redirects(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = {}

    def fake_get(url, params, headers, timeout):
        sent.update(params=params, headers=headers)
        page = {"pageid": 1, "title": "Zürich", "extract": GUIDE}
        return FakeResponse({"query": {"pages": {"1": page}}})

    monkeypatch.setattr(wikivoyage.httpx, "get", fake_get)
    assert fetch_guide("Zurich") == ("Zürich", GUIDE)
    assert sent["params"]["redirects"] == 1
    assert "travel-planner-agent" in sent["headers"]["User-Agent"]


def test_missing_guide_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    missing = {"query": {"pages": {"-1": {"title": "Atlantis", "missing": ""}}}}
    monkeypatch.setattr(wikivoyage.httpx, "get", lambda *a, **k: FakeResponse(missing))
    with pytest.raises(LookupError, match="Atlantis"):
        fetch_guide("Atlantis")
