# 0002. Use a supervisor multi-agent architecture

- **Status:** Accepted
- **Date:** 2026-12-09

## Context

A trip plan combines several independent tasks: finding flights, finding hotels, building an
itinerary and gathering practical information. A single agent holding every tool and
instruction becomes harder to prompt, test and evaluate as the tool set grows.

## Decision

A supervisor agent plans the request, delegates tasks to specialised workers (flights,
hotels, itinerary, practical information) exposed to it as tools, and merges their results.
Independent workers run in parallel.

## Consequences

- Each worker has a focused prompt and tool set, and can be evaluated separately.
- New capabilities are added as new workers or tools without redesigning the system.
- More LLM calls per request, increasing cost and latency; mitigated with per-worker step
  limits, smaller models for simple workers and prompt caching.
- The system starts as a single agent and moves to this architecture once the worker
  boundaries are proven.
