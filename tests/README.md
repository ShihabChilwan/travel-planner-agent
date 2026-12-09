# tests

Unit and integration tests, run with `uv run pytest`. Tests are deterministic and make no
calls to external models or APIs; external services are replaced with fakes.

Answer quality is measured separately by the evaluation suite in `evals/`.
