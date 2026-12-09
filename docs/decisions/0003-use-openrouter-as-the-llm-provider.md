# 0003. Use OpenRouter as the LLM provider

- **Status:** Accepted
- **Date:** 2026-12-09

## Context

Model quality, tool-calling reliability and price vary between providers and change over
time. Committing to one provider's API makes comparing and switching models costly.

## Decision

Access models through OpenRouter, using LangChain's OpenAI-compatible chat model with the
OpenRouter base URL. The model is set by configuration (`LLM_MODEL`).

## Consequences

- One API key and one integration give access to models from many providers.
- Models are selected by evaluation results (tool-call accuracy, quality, cost) and changed
  without code changes.
- Tool-calling support differs between models, so the chosen model is pinned in configuration
  and re-evaluated before any change.
- Adds a dependency on an intermediary service between the application and model providers.
