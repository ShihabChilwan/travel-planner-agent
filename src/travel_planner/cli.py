"""Command-line interface: `travel-planner [--version | check | plan | ingest | eval]`."""

import argparse
import asyncio
import sys
import time

from pydantic import ValidationError

from travel_planner import __version__
from travel_planner.agent import plan_trip
from travel_planner.checks import run_checks
from travel_planner.config import Settings, get_settings
from travel_planner.database import DatabaseUnavailableError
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


def plan(message: str, as_json: bool, thread: str | None = None, user: str | None = None) -> int:
    """Run the agent on one message and print the plan. Returns the exit code."""
    settings = load_settings()
    if settings is None:
        return 2
    warning = configure_tracing(settings)
    if warning:
        print(warning, file=sys.stderr)

    print("Planning... (this makes live model and tool requests)", file=sys.stderr)
    started = time.perf_counter()
    metadata = {"model": settings.llm_model, "provider": settings.llm_provider or "auto"}
    if thread is not None:
        metadata["thread"] = thread
    try:
        result = asyncio.run(plan_trip(message, metadata=metadata, thread_id=thread, user_id=user))
    except DatabaseUnavailableError as error:
        print(f"--thread and --user need the database. {error}", file=sys.stderr)
        return 2
    seconds = time.perf_counter() - started

    if result.plan is None:
        print("The agent did not produce a valid plan.", file=sys.stderr)
        return 1
    print(result.plan.model_dump_json(indent=2) if as_json else render_plan(result.plan))
    tracing = f", traced in LangSmith project {settings.langsmith_project!r}"
    print(
        f"\n{result.tool_calls} tool calls, {seconds:.1f} s"
        + (tracing if settings.langsmith_tracing and not warning else ""),
        file=sys.stderr,
    )
    return 0


def evaluate(case_ids: list[str], use_judge: bool, langsmith: bool, concurrency: int) -> int:
    """Run the evaluation dataset through the agent and print the scores."""
    from travel_planner import evaluation
    from travel_planner.llm import get_chat_model

    settings = load_settings()
    if settings is None:
        return 2
    warning = configure_tracing(settings)
    if warning:
        print(warning, file=sys.stderr)
    cases = evaluation.load_cases()
    if case_ids:
        cases = [case for case in cases if case["id"] in case_ids]
        if not cases:
            print(f"No cases match {case_ids}.", file=sys.stderr)
            return 2
    judge = get_chat_model(settings, model=settings.judge_model) if use_judge else None

    if langsmith:
        if settings.langsmith_api_key is None:
            print("--langsmith needs LANGSMITH_API_KEY.", file=sys.stderr)
            return 2
        from langsmith import Client

        client = Client(api_key=settings.langsmith_api_key.get_secret_value())
        print(f"Running {len(cases)} cases as a LangSmith experiment...", file=sys.stderr)
        asyncio.run(
            evaluation.run_langsmith_experiment(
                client, cases, judge, settings.llm_model, concurrency
            )
        )
        print("Done: open the dataset's Experiments tab in LangSmith.", file=sys.stderr)
        return 0

    print(f"Running {len(cases)} cases (live requests)...", file=sys.stderr)
    results, summary = asyncio.run(evaluation.run_evaluation(cases, judge, concurrency))
    print(evaluation.format_table(results, summary))
    path = evaluation.save_report(results, summary, settings.llm_model)
    print(f"\nFull report: {path}", file=sys.stderr)
    return 0


async def ingest_cities(settings: Settings, cities: list[str]) -> int:
    """Load each city's guide into the knowledge base. Returns the exit code."""
    from travel_planner.database import connect
    from travel_planner.knowledge import create_table, get_embeddings, ingest_city

    connection = await connect(settings)
    embeddings = get_embeddings(settings)
    failures = 0
    async with connection:
        await create_table(connection, settings.embedding_dimensions)
        for city in cities:
            try:
                chunk_count = await ingest_city(connection, city, embeddings)
                print(f"{city}: {chunk_count} chunks")
            except Exception as error:
                failures += 1
                print(f"{city}: failed ({type(error).__name__}: {error})", file=sys.stderr)
    return 1 if failures else 0


def ingest(cities: list[str]) -> int:
    """Download, chunk, embed and store city guides. Returns the exit code."""
    from travel_planner.knowledge import DEFAULT_CITIES

    settings = load_settings()
    if settings is None:
        return 2
    try:
        return asyncio.run(ingest_cities(settings, cities or DEFAULT_CITIES))
    except DatabaseUnavailableError as error:
        print(error, file=sys.stderr)
        return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="travel-planner", description="Travel Planner Agent")
    parser.add_argument("--version", action="version", version=f"travel-planner {__version__}")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("check", help="check that the API keys and model work (live requests)")
    plan_parser = commands.add_parser("plan", help="plan a trip from a message (live requests)")
    plan_parser.add_argument("message", help='the trip request, in quotes: "4 days in Lisbon..."')
    plan_parser.add_argument("--json", action="store_true", help="print the plan as JSON")
    plan_parser.add_argument(
        "--thread", help="continue (or start) a saved conversation with this name"
    )
    plan_parser.add_argument(
        "--user", help="remember this traveller's lasting preferences across conversations"
    )
    ingest_parser = commands.add_parser("ingest", help="load city guides into the database")
    ingest_parser.add_argument("cities", nargs="*", help="cities to load (default: all)")
    eval_parser = commands.add_parser("eval", help="run the evaluation dataset (live requests)")
    eval_parser.add_argument("--case", action="append", default=[], help="run only this case id")
    eval_parser.add_argument("--no-judge", action="store_true", help="code checks only")
    eval_parser.add_argument("--langsmith", action="store_true", help="run as an experiment")
    eval_parser.add_argument("--concurrency", type=int, default=4, help="cases run at once")
    args = parser.parse_args(argv)

    if args.command == "check":
        return check()
    if args.command == "ingest":
        return ingest(args.cities)
    if args.command == "eval":
        try:
            return evaluate(args.case, not args.no_judge, args.langsmith, args.concurrency)
        finally:
            flush_traces()
    if args.command == "plan":
        try:
            return plan(args.message, args.json, args.thread, args.user)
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
