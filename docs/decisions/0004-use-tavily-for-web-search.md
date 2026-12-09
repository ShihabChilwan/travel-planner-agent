# 0004. Use Tavily for web search

- **Status:** Accepted
- **Date:** 2026-12-09

## Context

Flight and hotel options, prices, visa rules and events change constantly and cannot be
answered from model knowledge or a static index.

## Decision

Use Tavily, a search API designed for LLM agents, for live information. Stable reference
content (city guides) is served by retrieval instead.

## Consequences

- Search results arrive as cleaned text suited to LLM input.
- Results are web pages, not structured booking data: prices are estimates and are labelled
  with their source and retrieval date. Structured flight and hotel APIs are a later option.
- Search usage is metered; evaluation runs cache search results to stay within quota and to
  make runs repeatable.
- Retrieved web content is untrusted input and passes through guardrails against prompt
  injection.
