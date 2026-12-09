-- Runs once, when the database volume is first created.
-- pgvector adds the vector column type, distance operators and HNSW indexes.
CREATE EXTENSION IF NOT EXISTS vector;
