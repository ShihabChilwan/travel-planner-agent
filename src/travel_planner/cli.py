"""Command-line interface: `travel-planner [--version | check]`."""

import argparse
import sys

from pydantic import ValidationError

from travel_planner import __version__
from travel_planner.checks import run_checks
from travel_planner.config import get_settings

LABELS = {True: "OK  ", False: "FAIL", None: "SKIP"}


def check() -> int:
    """Run the live checks and print one line per service. Returns the exit code."""
    try:
        settings = get_settings()
    except ValidationError as error:
        print(f"Configuration error:\n{error}", file=sys.stderr)
        return 2
    results = run_checks(settings)
    for result in results:
        print(f"[{LABELS[result.ok]}] {result.name}: {result.detail}")
    return 1 if any(result.ok is False for result in results) else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="travel-planner", description="Travel Planner Agent")
    parser.add_argument("--version", action="version", version=f"travel-planner {__version__}")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("check", help="check that the API keys and model work (live requests)")
    args = parser.parse_args(argv)

    if args.command == "check":
        return check()
    print(f"travel-planner {__version__}")
    return 0


def run() -> None:
    """Console-script entry point: exit with the command's status code."""
    sys.exit(main())
