# 0007. Use uv for Python project management

- **Status:** Accepted
- **Date:** 2026-12-09

## Context

The project needs reproducible installs across Windows, macOS, Linux and CI, a pinned Python
version, and separate development dependencies.

## Decision

Use uv for Python installation, virtual environments, dependency management and running
commands. Dependencies are declared in `pyproject.toml` and locked in `uv.lock`.

## Consequences

- `uv sync` installs identical versions on every machine; CI fails if the lockfile is out
  of date (`uv sync --locked`).
- uv installs the pinned Python version itself.
- Contributors need uv installed; `pip` workflows are not supported directly.
