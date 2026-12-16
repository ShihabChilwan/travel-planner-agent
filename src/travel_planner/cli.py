"""Command-line interface: `travel-planner [--version | check | plan MESSAGE]`."""

import argparse
import sys
import time

from pydantic import ValidationError

from travel_planner import __version__
from travel_planner.agent import plan_trip
from travel_planner.checks import run_checks
from travel_planner.config import Settings, get_settings
from travel_planner.render import render_plan
from travel_planner.tracing import configure_tracing

LABELS = {True: "OK  ", False: "FAIL", None: "SKIP"}


def load_settings() -> Settings | None:
    try:
        return get_settings()
    except ValidationError as error:
        print(f"Configuration error:\n{error}", file=sys.stderr)
        return None


def check() -> int:
    """Run the live checks and print one line per service. Returns the exit code."""
    settings = load_settings()
    if settings is None:
        return 2
    results = run_checks(settings)
    for result in results:
        print(f"[{LABELS[result.ok]}] {result.name}: {result.detail}")
    return 1 if any(result.ok is False for result in results) else 0


def plan(message: str, as_json: bool) -> int:
    """Run the agent on one message and print the plan. Returns the exit code."""
    settings = load_settings()
    if settings is None:
        return 2
    warning = configure_tracing(settings)
    if warning:
        print(warning, file=sys.stderr)

    print("Planning... (this makes live model and search requests)", file=sys.stderr)
    started = time.perf_counter()
    result = plan_trip(
        message,
        metadata={"model": settings.llm_model, "provider": settings.llm_provider or "auto"},
    )
    seconds = time.perf_counter() - started

    if result.plan is None:
        print("The agent did not produce a valid plan.", file=sys.stderr)
        return 1
    print(result.plan.model_dump_json(indent=2) if as_json else render_plan(result.plan))
    tracing = f", traced in LangSmith project {settings.langsmith_project!r}"
    print(
        f"\n{result.searches} searches, {seconds:.1f} s"
        + (tracing if settings.langsmith_tracing and not warning else ""),
        file=sys.stderr,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="travel-planner", description="Travel Planner Agent")
    parser.add_argument("--version", action="version", version=f"travel-planner {__version__}")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("check", help="check that the API keys and model work (live requests)")
    plan_parser = commands.add_parser("plan", help="plan a trip from a message (live requests)")
    plan_parser.add_argument("message", help='the trip request, in quotes: "4 days in Lisbon..."')
    plan_parser.add_argument("--json", action="store_true", help="print the plan as JSON")
    args = parser.parse_args(argv)

    if args.command == "check":
        return check()
    if args.command == "plan":
        try:
            return plan(args.message, args.json)
        finally:
            flush_traces()
    print(f"travel-planner {__version__}")
    return 0


def flush_traces() -> None:
    """Wait for traces to finish uploading before the process exits."""
    from langchain_core.tracers.langchain import wait_for_all_tracers

    wait_for_all_tracers()


def run() -> None:
    """Console-script entry point: exit with the command's status code."""
    sys.exit(main())
