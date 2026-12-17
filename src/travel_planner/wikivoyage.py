"""City guides from Wikivoyage, split into chunks for retrieval.

Wikivoyage is a free travel guide licensed CC BY-SA 4.0: answers that use it must
credit it, so every chunk keeps the URL of the page it came from.
"""

import re
from dataclasses import dataclass

import httpx
from langchain_text_splitters import RecursiveCharacterTextSplitter

API_URL = "https://en.wikivoyage.org/w/api.php"
PAGE_URL = "https://en.wikivoyage.org/wiki/"
LICENSE = "CC BY-SA 4.0"
# Wikimedia asks API clients to identify themselves.
USER_AGENT = "travel-planner-agent/0.1 (https://github.com/ShihabChilwan/travel-planner-agent)"
CHUNK_CHARS = 1200
CHUNK_OVERLAP = 150
TIMEOUT_SECONDS = 30

# Sections that only point elsewhere, so they add nothing to search.
SKIPPED_SECTIONS = {"Go next", "Districts"}


@dataclass
class Chunk:
    city: str
    title: str
    section: str
    url: str
    content: str


def fetch_guide(city: str) -> tuple[str, str]:
    """Download a city's guide as plain text. Returns the page title and the text."""
    response = httpx.get(
        API_URL,
        params={
            "action": "query",
            "prop": "extracts",
            "explaintext": 1,
            "exsectionformat": "wiki",
            "titles": city,
            "redirects": 1,
            "format": "json",
        },
        headers={"User-Agent": USER_AGENT},
        timeout=TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    pages = response.json()["query"]["pages"]
    page = next(iter(pages.values()))
    if "missing" in page or not page.get("extract"):
        raise LookupError(f"Wikivoyage has no guide called {city!r}")
    return page["title"], page["extract"]


def split_sections(text: str) -> list[tuple[str, str]]:
    """Split a guide into its top-level sections: (heading, text).

    Headings look like '== Eat =='. Lower-level headings ('=== Budget ===') stay inside
    their section as plain lines, so the text keeps its structure.
    """
    sections = []
    heading = "Introduction"
    lines: list[str] = []
    for line in text.splitlines():
        top_level = re.fullmatch(r"==\s*([^=].*?)\s*==", line.strip())
        if top_level:
            sections.append((heading, "\n".join(lines).strip()))
            heading = top_level.group(1)
            lines = []
            continue
        sub_heading = re.fullmatch(r"={3,}\s*(.+?)\s*={3,}", line.strip())
        lines.append(sub_heading.group(1) + ":" if sub_heading else line)
    sections.append((heading, "\n".join(lines).strip()))
    return [(name, body) for name, body in sections if body and name not in SKIPPED_SECTIONS]


def make_chunks(city: str, title: str, text: str) -> list[Chunk]:
    """Split a guide into chunks of about CHUNK_CHARS characters, section by section.

    Each chunk starts with the city and section name, so it still makes sense when it is
    retrieved on its own.
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_CHARS, chunk_overlap=CHUNK_OVERLAP)
    url = PAGE_URL + title.replace(" ", "_")
    chunks = []
    for section, body in split_sections(text):
        for piece in splitter.split_text(body):
            content = f"{title}, {section}:\n{piece}"
            chunks.append(Chunk(city, title, section, url, content))
    return chunks
