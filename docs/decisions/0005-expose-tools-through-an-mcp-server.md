# 0005. Expose tools through an MCP server

- **Status:** Accepted
- **Date:** 2026-12-09

## Context

External tools (web search, weather) could be implemented as functions inside the agent
application or provided by a separate server over the Model Context Protocol (MCP).

## Decision

Implement external tools in a dedicated MCP server built with FastMCP, and load them into
the agent with `langchain-mcp-adapters`.

## Consequences

- Tools are defined once and usable by any MCP client, not only this agent.
- Tools can be developed, tested and deployed independently of the agent.
- Adds a process boundary, so tool calls carry a small serialisation and transport cost.
- Tool definitions and results crossing the boundary are treated as untrusted and validated.
