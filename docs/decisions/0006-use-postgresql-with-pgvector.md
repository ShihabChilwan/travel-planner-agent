# 0006. Use PostgreSQL with pgvector for state, memory and retrieval

- **Status:** Accepted
- **Date:** 2026-12-09

## Context

The application stores three kinds of data: conversation checkpoints, long-term user memory
and vector embeddings for retrieval. Options included separate systems (for example SQLite
plus a dedicated vector database such as Chroma) or a single PostgreSQL database.

## Decision

Use one PostgreSQL database with the pgvector extension: `PostgresSaver` for checkpoints,
`PostgresStore` for long-term memory, and pgvector tables for embeddings. Local development
runs the `pgvector/pgvector` image through Docker Compose.

## Consequences

- One system to run, back up and secure.
- The same setup runs locally and on managed PostgreSQL services that support pgvector.
- Docker is required for local development.
- A dedicated vector database may outperform pgvector at very large scale; this is not
  expected at the project's scale.
