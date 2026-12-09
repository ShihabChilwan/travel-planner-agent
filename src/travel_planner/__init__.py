"""Travel Planner Agent: a multi-agent AI travel planner."""

from importlib.metadata import version

__version__ = version("travel-planner")


def main() -> None:
    """Command-line entry point. For now it only proves the package installs and runs."""
    print(f"travel-planner {__version__}")
