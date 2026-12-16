"""The trip planning agent: a LangGraph loop of model calls and tool calls.

    START -> model --web_search--> search -> model   (repeat while it needs information)
                   --TripPlan----> finish -> END     (the answer; invalid -> back to model)
                   --broken call-> repair -> model   (told why the call could not be read)
                   --plain text--> nudge  -> model   (reminded to answer with TripPlan)

The model sees two tools: `web_search`, which our code runs, and `TripPlan`, the
structured answer, which ends the run. Limits on searches and retries keep every run
bounded in time and cost.
"""

from dataclasses import dataclass
from datetime import date
from importlib.resources import files
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph import END, START, MessagesState, StateGraph
from pydantic import ValidationError

from travel_planner.llm import get_chat_model
from travel_planner.schemas import TripPlan
from travel_planner.tools import SearchFunction, build_web_search

ANSWER_TOOL = "TripPlan"
MAX_SEARCHES = 8
MAX_CORRECTIONS = 2


def system_prompt(today: date) -> str:
    """Load the system prompt and fill in today's date, needed to spot past dates."""
    template = files("travel_planner.prompts").joinpath("trip_planner.md").read_text("utf-8")
    return template.replace("{today}", today.isoformat())


class AgentState(MessagesState):
    plan: TripPlan | None
    searches: int
    corrections: int


@dataclass
class AgentResult:
    plan: TripPlan | None
    messages: list[AnyMessage]
    searches: int


def build_agent(
    model: BaseChatModel | None = None,
    search: SearchFunction | None = None,
    max_searches: int = MAX_SEARCHES,
):
    """Build and compile the agent graph. Tests pass a fake model and search function."""
    model = model or get_chat_model()
    web_search = build_web_search(search)
    with_search = model.bind_tools([web_search, TripPlan])
    answer_only = model.bind_tools([TripPlan])

    def call_model(state: AgentState) -> dict:
        if state["searches"] >= max_searches:
            note = SystemMessage(
                f"You have used all {max_searches} searches. Call TripPlan now with your "
                "best answer, marking anything you could not confirm as an estimate."
            )
            return {"messages": [answer_only.invoke([*state["messages"], note])]}
        return {"messages": [with_search.invoke(state["messages"])]}

    def route(state: AgentState) -> Literal["search", "finish", "repair", "nudge", "__end__"]:
        last = state["messages"][-1]
        calls = last.tool_calls if isinstance(last, AIMessage) else []
        broken = last.invalid_tool_calls if isinstance(last, AIMessage) else []
        if broken:
            return "repair" if state["corrections"] < MAX_CORRECTIONS else END
        if any(call["name"] == web_search.name for call in calls):
            return "search"
        if calls:
            return "finish"
        return "nudge" if state["corrections"] < MAX_CORRECTIONS else END

    def run_searches(state: AgentState) -> dict:
        replies, searches = [], state["searches"]
        for call in state["messages"][-1].tool_calls:
            if call["name"] == web_search.name and searches < max_searches:
                content = web_search.invoke(call["args"])
                searches += 1
            elif call["name"] == web_search.name:
                content = "Search limit reached. Call TripPlan with your best answer."
            else:
                content = "Not accepted while searching. Call TripPlan alone when done."
            replies.append(ToolMessage(content, tool_call_id=call["id"]))
        return {"messages": replies, "searches": searches}

    def finish(state: AgentState) -> dict:
        calls = state["messages"][-1].tool_calls
        try:
            plan = TripPlan.model_validate(calls[0]["args"])
        except ValidationError as error:
            feedback = f"TripPlan was invalid. Fix these errors and call it again:\n{error}"
            replies = [ToolMessage(feedback, tool_call_id=call["id"]) for call in calls]
            return {"messages": replies, "corrections": state["corrections"] + 1}
        return {"plan": plan}

    def after_finish(state: AgentState) -> Literal["model", "__end__"]:
        if state.get("plan") is None and state["corrections"] <= MAX_CORRECTIONS:
            return "model"
        return END

    def repair(state: AgentState) -> dict:
        """Answer every call in a reply that contained a tool call we could not read."""
        last = state["messages"][-1]
        replies = [
            ToolMessage(
                f"This {call['name']} call could not be read ({call.get('error') or 'invalid'})."
                " The arguments must be valid JSON. Keep the answer concise and call it again.",
                tool_call_id=call["id"],
            )
            for call in last.invalid_tool_calls
        ]
        replies += [
            ToolMessage("Not run: fix the invalid call first.", tool_call_id=call["id"])
            for call in last.tool_calls
        ]
        return {"messages": replies, "corrections": state["corrections"] + 1}

    def nudge(state: AgentState) -> dict:
        reminder = HumanMessage("Answer by calling the TripPlan tool, not with plain text.")
        return {"messages": [reminder], "corrections": state["corrections"] + 1}

    graph = StateGraph(AgentState)
    graph.add_node("model", call_model)
    graph.add_node("search", run_searches)
    graph.add_node("finish", finish)
    graph.add_node("repair", repair)
    graph.add_node("nudge", nudge)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", route)
    graph.add_edge("search", "model")
    graph.add_conditional_edges("finish", after_finish)
    graph.add_edge("repair", "model")
    graph.add_edge("nudge", "model")
    return graph.compile()


def plan_trip(
    message: str,
    agent=None,
    today: date | None = None,
    metadata: dict[str, str] | None = None,
) -> AgentResult:
    """Run the agent on one traveller message and return its plan and transcript.

    `metadata` is attached to the LangSmith trace, so runs can be filtered by it.
    """
    agent = agent or build_agent()
    state = agent.invoke(
        {
            "messages": [
                SystemMessage(system_prompt(today or date.today())),
                HumanMessage(message),
            ],
            "plan": None,
            "searches": 0,
            "corrections": 0,
        },
        config={
            "recursion_limit": 2 * (MAX_SEARCHES + MAX_CORRECTIONS) + 10,
            "run_name": "plan_trip",
            "metadata": metadata or {},
        },
    )
    return AgentResult(state.get("plan"), state["messages"], state["searches"])
