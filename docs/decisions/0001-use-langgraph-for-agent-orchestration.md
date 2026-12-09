# 0001. Use LangGraph for agent orchestration

- **Status:** Accepted
- **Date:** 2026-12-09

## Context

The agent needs persistent conversation state, long-term memory across sessions, human
approval steps, parallel execution of sub-tasks and streaming responses. The main options
were LangGraph, CrewAI, the OpenAI Agents SDK and a hand-written agent loop.

## Decision

Use LangGraph, with LangChain chat models and tools. The application is modelled as a graph
of nodes and edges over a shared state.

## Consequences

- Checkpointers, stores, `interrupt()` and `Send` cover persistence, memory, approval steps
  and parallel fan-out without custom infrastructure.
- Works with any model provider through LangChain's chat model interface.
- Native tracing integration with LangSmith.
- More code and concepts than role-based frameworks such as CrewAI; control is preferred
  over speed of setup.
