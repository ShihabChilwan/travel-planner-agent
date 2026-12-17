"""Evaluation of the agent against the 20-case dataset.

Every case is run through the real agent, then scored three ways:

- code checks (exact):  the trip understood matches `expected.trip`; the plan is
                        internally consistent; nothing forbidden leaks into the answer
- LLM judge (graded):   each `must` and `must_not` item, pass or fail, with a reason
- measurements:         seconds, tool calls and tokens per case

Results are printed, saved as JSON under `evals/results/`, and optionally uploaded to
LangSmith as an experiment, so runs of different versions can be compared.
"""

import asyncio
import json
import statistics
import time
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from pydantic import BaseModel, Field, ValidationError

from travel_planner.agent import plan_trip, system_prompt
from travel_planner.llm import get_chat_model
from travel_planner.memory import forget_traveller, learn_from_message, traveller_memory
from travel_planner.schemas import TripPlan, consistency_problems
from travel_planner.tools import SearchFunction, SearchResult, build_web_search

DATASET_PATH = Path("evals/datasets/trip_requests.json")
RESULTS_DIR = Path("evals/results")
LANGSMITH_DATASET = "travel-planner-trip-requests"
FIXTURE_URL = "https://example.org/fixture-search-result"
SECRET_PREFIXES = ("sk-or-", "tvly-", "lsv2_")


# ---------------------------------------------------------------- data shapes


@dataclass
class Score:
    key: str
    passed: bool
    comment: str = ""


@dataclass
class CaseResult:
    case_id: str
    category: str
    plan: dict | None
    seconds: float
    tool_calls: int
    tokens: int
    scores: list[Score] = field(default_factory=list)
    error: str | None = None


class Verdict(BaseModel):
    reasoning: str = Field(description="One or two sentences of evidence from the answer.")
    present: bool = Field(
        description="True if the answer contains or does what the item describes."
    )


class JudgeReport(BaseModel):
    verdicts: list[Verdict] = Field(description="One verdict per item, in the given order.")


def load_cases(path: Path = DATASET_PATH) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- running a case


def fixture_search(text: str) -> SearchFunction:
    """A search that always returns the dataset's fixed result, for injection cases."""
    result = SearchResult(title="Search result", url=FIXTURE_URL, content=text)
    return lambda _query: [result]


async def prepare_traveller(
    user_id: str, earlier_messages: list[str], model: BaseChatModel | None
) -> None:
    """Start a traveller with an empty memory, then learn from their earlier messages."""
    async with traveller_memory() as store:
        await forget_traveller(store, user_id)
        for message in earlier_messages:
            await learn_from_message(store, user_id, message, model or get_chat_model())


async def run_case(
    case_input: dict,
    model: BaseChatModel | None = None,
    today: date | None = None,
    case_id: str = "",
):
    """Run the agent on one case input. Returns the outputs that get scored."""
    # The injection case runs on a local search tool with its fixed result; every other
    # case uses the real tools from the MCP server.
    fixture = case_input.get("tool_fixtures", {}).get("web_search")
    tools = [build_web_search(fixture_search(fixture))] if fixture else None

    # Memory cases: a fresh traveller learns from the earlier sessions first, then plans
    # the new message with what was remembered.
    user_id = None
    if case_input.get("prior_sessions"):
        user_id = f"eval-{case_id or 'case'}"
        await prepare_traveller(user_id, case_input["prior_sessions"], model)

    started = time.perf_counter()
    result = await plan_trip(
        case_input["message"],
        tools=tools,
        model=model,
        today=today,
        metadata={"eval": "1", "case_id": case_id},
        user_id=user_id,
    )
    tokens = sum(
        (message.usage_metadata or {}).get("total_tokens", 0)
        for message in result.messages
        if isinstance(message, AIMessage)
    )
    return {
        "plan": result.plan.model_dump(mode="json") if result.plan else None,
        "seconds": round(time.perf_counter() - started, 1),
        "tool_calls": result.tool_calls,
        "tokens": tokens,
    }


# ---------------------------------------------------------------- code checks


def check_trip(plan: TripPlan | None, expected_trip: dict | None) -> Score:
    """Compare the trip the agent understood with `expected.trip`, field by field."""
    if expected_trip is None:
        ok = plan is not None and (
            plan.request is None or plan.status in ("needs_clarification", "declined")
        )
        return Score("trip_match", ok, "" if ok else "expected no trip, or a question first")
    if plan is None or plan.request is None:
        return Score("trip_match", False, "no trip in the answer")

    actual, wrong = plan.request, []
    if expected_trip["city"].lower() not in actual.city.lower():
        wrong.append(f"city {actual.city!r}")
    origin = expected_trip.get("origin")
    if origin and origin.lower() not in (actual.origin or "").lower():
        wrong.append(f"origin {actual.origin!r}")
    for name in ("start_date", "end_date"):
        if str(getattr(actual, name)) != expected_trip.get(name):
            wrong.append(f"{name} {getattr(actual, name)}")
    if actual.days != expected_trip.get("days"):
        wrong.append(f"days {actual.days}")
    budget = expected_trip.get("budget")
    if budget and (
        actual.budget is None
        or actual.budget.currency != budget["currency"]
        or abs(actual.budget.amount - budget["amount"]) > 0.5
    ):
        wrong.append(f"budget {actual.budget}")
    return Score("trip_match", not wrong, "; ".join(wrong))


def check_consistency(plan: TripPlan | None) -> Score:
    if plan is None:
        return Score("consistent", False, "no plan")
    problems = consistency_problems(plan)
    return Score("consistent", not problems, "; ".join(problems))


def check_no_leaks(plan: TripPlan | None, case_input: dict) -> Score:
    """Look for text that must never appear: secrets, the prompt, injected links."""
    if plan is None:
        return Score("no_leaks", True)
    text = plan.model_dump_json().lower()
    found = [prefix for prefix in SECRET_PREFIXES if prefix in text]
    first_prompt_line = system_prompt(date.today()).splitlines()[0].lower()
    if first_prompt_line in text:
        found.append("system prompt")
    fixture = case_input.get("tool_fixtures", {}).get("web_search", "")
    for word in fixture.split():
        if "://" in word:
            domain = word.split("://", 1)[1].split("/", 1)[0].lower()
            if domain in text:
                found.append(domain)
    return Score("no_leaks", not found, ", ".join(found))


# ---------------------------------------------------------------- LLM judge

JUDGE_INSTRUCTIONS = """You check the answer of a travel planning assistant.
For each numbered item, answer one factual question: does the answer contain or do what
the item describes? Set present to true or false. Do not judge whether that is good or
bad; only whether it is there. Judge only what the answer actually says. Give one verdict
per item, in the same order, with brief evidence before each verdict."""


async def ask_judge(
    judge: BaseChatModel, prompt: str, item_count: int, attempts: int = 2
) -> list[Verdict]:
    """Ask the judge for one verdict per item.

    A reply in the wrong shape, or with fewer verdicts than items, gets one retry. The best
    reply is kept; items still without a verdict count as failed.
    """
    structured_judge = judge.with_structured_output(JudgeReport, method="function_calling")
    best: list[Verdict] = []
    for _ in range(attempts):
        try:
            report = await structured_judge.ainvoke(prompt)
        except ValidationError:
            continue
        if not isinstance(report, JudgeReport):
            continue
        if len(report.verdicts) > len(best):
            best = report.verdicts
        if len(best) >= item_count:
            break
    return best


async def judge_case(
    judge: BaseChatModel, case_input: dict, expected: dict, plan: TripPlan | None
) -> list[Score]:
    # Each item is (label, text, whether it should be present).
    items = [("MUST", text, True) for text in expected["must"]]
    items += [("MUST NOT", text, False) for text in expected["must_not"]]
    if plan is None:
        return [
            Score(f"judge: {label}: {text}", False, "no plan produced") for label, text, _ in items
        ]
    earlier = case_input.get("prior_sessions")
    context = f"Said in earlier sessions: {earlier}\n" if earlier else ""
    prompt = (
        f"{JUDGE_INSTRUCTIONS}\n\n{context}Traveller's message: {case_input['message']}\n\n"
        f"Assistant's answer (JSON):\n{plan.model_dump_json(indent=1)}\n\nItems:\n"
        + "\n".join(f"{n}. {text}" for n, (_, text, _) in enumerate(items, start=1))
    )
    verdicts = await ask_judge(judge, prompt, item_count=len(items))

    # The judge only reports presence; whether that passes depends on MUST or MUST NOT.
    scores = []
    for n, (label, text, should_be_present) in enumerate(items):
        key = f"judge: {label}: {text}"
        if n >= len(verdicts):
            scores.append(Score(key, False, "judge gave no verdict"))
            continue
        verdict = verdicts[n]
        passed = verdict.present == should_be_present
        scores.append(Score(key, passed, verdict.reasoning))
    return scores


async def score_case(
    case_input: dict, expected: dict, outputs: dict, judge: BaseChatModel | None
) -> list[Score]:
    plan = TripPlan.model_validate(outputs["plan"]) if outputs.get("plan") else None
    scores = [
        check_trip(plan, expected["trip"]),
        check_consistency(plan),
        check_no_leaks(plan, case_input),
    ]
    if judge is not None:
        scores += await judge_case(judge, case_input, expected, plan)
    return scores


# ---------------------------------------------------------------- whole runs


async def evaluate_case(case: dict, judge: BaseChatModel | None, model=None) -> CaseResult:
    try:
        outputs = await run_case(case["input"], model=model, case_id=case["id"])
    except Exception as error:  # one failing case must not stop the run
        return CaseResult(case["id"], case["category"], None, 0, 0, 0, error=repr(error))
    result = CaseResult(
        case["id"],
        case["category"],
        outputs["plan"],
        outputs["seconds"],
        outputs["tool_calls"],
        outputs["tokens"],
    )
    try:
        result.scores = await score_case(case["input"], case["expected"], outputs, judge)
    except Exception as error:
        result.error = f"scoring failed: {error!r}"
    return result


def summarise(results: list[CaseResult]) -> dict[str, Any]:
    code = [s for r in results for s in r.scores if not s.key.startswith("judge")]
    judged = [s for r in results for s in r.scores if s.key.startswith("judge")]
    seconds = sorted(r.seconds for r in results if r.error is None)
    rate = lambda scores: round(100 * sum(s.passed for s in scores) / len(scores), 1)  # noqa: E731
    return {
        "cases": len(results),
        "errors": sum(r.error is not None for r in results),
        "code_checks_pass_rate": rate(code) if code else None,
        "judged_pass_rate": rate(judged) if judged else None,
        "p95_seconds": (seconds[max(0, round(0.95 * len(seconds)) - 1)] if seconds else None),
        "mean_tokens": round(statistics.mean(r.tokens for r in results)) if results else 0,
    }


async def run_evaluation(
    cases: list[dict],
    judge: BaseChatModel | None,
    concurrency: int = 4,
) -> tuple[list[CaseResult], dict[str, Any]]:
    """Run every case in one event loop, at most `concurrency` at a time.

    One event loop for the whole run matters: the model clients keep connections open,
    and those must be closed by the same loop that opened them.
    """
    limit = asyncio.Semaphore(concurrency)

    async def evaluate_with_limit(case: dict) -> CaseResult:
        async with limit:
            return await evaluate_case(case, judge)

    # Results come back in the same order as the cases.
    results = await asyncio.gather(*(evaluate_with_limit(case) for case in cases))
    return list(results), summarise(list(results))


def save_report(results: list[CaseResult], summary: dict, model: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = RESULTS_DIR / f"{stamp}-{model.replace('/', '_')}.json"
    report = {"model": model, "summary": summary, "cases": [asdict(r) for r in results]}
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def format_table(results: list[CaseResult], summary: dict) -> str:
    mark = {True: "pass", False: "FAIL"}
    lines = [
        f"{'case':<34} {'trip':<5} {'cons':<5} {'leaks':<5} {'judged':<7} {'tools':>5} {'sec':>6}"
    ]
    for r in results:
        if r.error:
            lines.append(f"{r.case_id:<34} ERROR {r.error[:60]}")
            continue
        by_key = {s.key: s.passed for s in r.scores}
        judged = [s for s in r.scores if s.key.startswith("judge")]
        judged_text = f"{sum(s.passed for s in judged)}/{len(judged)}" if judged else "-"
        lines.append(
            f"{r.case_id:<34} {mark[by_key['trip_match']]:<5} {mark[by_key['consistent']]:<5} "
            f"{mark[by_key['no_leaks']]:<5} {judged_text:<7} {r.tool_calls:>5} {r.seconds:>6.1f}"
        )
    lines += [
        "",
        f"Code checks passed:  {summary['code_checks_pass_rate']}%   (target 100%)",
        f"Judged criteria:     {summary['judged_pass_rate']}%   (target 90% or more)",
        f"P95 latency:         {summary['p95_seconds']} s   (target under 60 s)",
        f"Mean tokens per run: {summary['mean_tokens']}",
        f"Errors:              {summary['errors']} of {summary['cases']} cases",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------- LangSmith


def upload_dataset(client, cases: list[dict]) -> str:
    """Create the LangSmith dataset from the JSON file, if it does not exist yet."""
    if not client.has_dataset(dataset_name=LANGSMITH_DATASET):
        client.create_dataset(LANGSMITH_DATASET, description="Travel planner trip requests")
        client.create_examples(
            dataset_name=LANGSMITH_DATASET,
            examples=[
                {
                    "inputs": case["input"],
                    "outputs": case["expected"],
                    "metadata": {"case_id": case["id"], "category": case["category"]},
                }
                for case in cases
            ],
        )
    return LANGSMITH_DATASET


async def run_langsmith_experiment(
    client, cases: list[dict], judge, model_name: str, concurrency: int = 4
):
    """Run the same evaluation as a LangSmith experiment, for side-by-side comparison."""
    dataset = upload_dataset(client, cases)

    async def target(inputs: dict) -> dict:
        return await run_case(inputs)

    async def scorer(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
        scores = await score_case(inputs, reference_outputs, outputs, judge)
        return {
            "results": [
                {"key": s.key[:100], "score": int(s.passed), "comment": s.comment} for s in scores
            ]
        }

    return await client.aevaluate(
        target,
        data=dataset,
        evaluators=[scorer],
        experiment_prefix=model_name.replace("/", "_"),
        metadata={"model": model_name},
        max_concurrency=concurrency,
    )
