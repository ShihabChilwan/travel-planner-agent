# 0008. Retrieve city guides from Wikivoyage with pgvector

- **Status:** Accepted
- **Date:** 2026-12-18

## Context

Web search returns current but scattered information, and every search costs a request.
Lasting background about a city (neighbourhoods, sights, food, getting around, safety)
rarely changes and is better served from a prepared knowledge base. The base needs a
source that may be reused, an embedding model, and a place to store and search vectors.

## Decision

- **Source:** English Wikivoyage, downloaded as plain text through its API. Content is
  licensed CC BY-SA 4.0; every chunk keeps its page URL, and answers that use it credit
  Wikivoyage.
- **Chunking:** each guide is split into its top-level sections, then into chunks of about
  1,200 characters with 150 characters of overlap. Each chunk starts with the city and
  section name, so it reads correctly on its own.
- **Embeddings:** an embedding model through OpenRouter's embeddings endpoint
  (`openai/text-embedding-3-small` by default), so one API key covers chat and
  embeddings.
- **Storage and search:** one `city_guide_chunks` table in the existing PostgreSQL
  database (ADR 0006), with an HNSW index and cosine distance, queried with plain SQL
  rather than a vector store library, filtered by city.
- **Access:** retrieval is a tool, `city_guide`, on the MCP server (ADR 0005), so the
  agent decides when background is needed.

## Consequences

- Background questions no longer need web searches, and the same answers are retrieved
  every time.
- The SQL is short and fully visible; switching to a vector store library later would
  only replace the storage functions.
- Guides must be ingested before use (`travel-planner ingest`), and refreshed to pick up
  Wikivoyage edits.
- Changing the embedding model or its dimensions requires dropping the table and
  ingesting again.
- Coverage is limited to ingested cities; for any other city the tool says so and the
  agent falls back to web search.
