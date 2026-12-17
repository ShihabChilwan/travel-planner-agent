"""The trip planning agent: a LangGraph loop of model calls and tool calls.

    START -> model --tool call---> tools  -> model   (repeat while it needs information)
                   --TripPlan----> finish -> END     (the answer; invalid -> back to model)
                   --broken call-> repair -> model   (told why the call could not be read)
                   --plain text--> nudge  -> model   (reminded to answer with TripPlan)

The model sees the travel tools (from the MCP server, or local ones in tests) and
`TripPlan`, the structured answer, which ends the run. Limits on tool calls and
corrections keep every run bounded in time and cost.

The nodes are `async` because the tools live in a separate process: while one tool call
waits for its answer, others can run at the same time.
"""

import asyncio
from contextlib import AsyncExitStack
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
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from pydantic import ValidationError

from travel_planner.llm import get_chat_model
from travel_planner.mcp_client import mcp_tools
from travel_planner.memory import (
    conversation_memory,
    learn_from_message,
    recall_preferences,
    traveller_memory,
)
from travel_planner.schemas import TripPlan

ANSWER_TOOL = "TripPlan"
MAX_TOOL_CALLS = 10
MAX_CORRECTIONS = 2


def system_prompt(today: date, preferences: list[str] | None = None) -> str:
    """Load the system prompt, fill in today's date (needed to spot past dates), and add
    the traveller's saved preferences, if any."""
    template = files("travel_planner.prompts").joinpath("trip_planner.md").read_text("utf-8")
    prompt = template.replace("{today}", today.isoformat())
    if preferences:
        listed = "\n".join(f"- {item}" for item in preferences)
        prompt += (
            "\n\n## What this traveller told you in earlier conversations\n\n"
            f"{listed}\n\nApply these to every suggestion without being asked again, and "
            "say in the summary how the plan respects them."
        )
    return prompt


def as_text(content: object) -> str:
    """Tool results from MCP arrive as a list of text blocks; join them into one string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = [block.get("text", "") for block in content if isinstance(block, dict)]
        return "\n".join(texts)
    return str(content)


class AgentState(MessagesState):
    plan: TripPlan | None
    tool_calls: int
    corrections: int


@dataclass
class AgentResult:
    plan: TripPlan | None
    messages: list[AnyMessage]
    tool_calls: int


def build_agent(
    tools: list[BaseTool],
    model: BaseChatModel | None = None,
    max_tool_calls: int = MAX_TOOL_CALLS,
    checkpointer: BaseCheckpointSaver | None = None,
):
    """Build and compile the agent graph around the given tools.

    With a checkpointer, the graph's state is saved after every step under a thread id,
    so a later run with the same thread id continues the conversation.
    """
    model = model or get_chat_model()
    tools_by_name = {tool.name: tool for tool in tools}
    with_tools = model.bind_tools([*tools, TripPlan])
    answer_only = model.bind_tools([TripPlan])

    async def call_model(state: AgentState) -> dict:
        # Once the tool budget is spent, only the answer is offered.
        if state["tool_calls"] >= max_tool_calls:
            note = SystemMessage(
                f"You have used all {max_tool_calls} tool calls. Call TripPlan now with your "
                "best answer, marking anything you could not confirm as an estimate."
            )
            reply = await answer_only.ainvoke([*state["messages"], note])
        else:
            reply = await with_tools.ainvoke(state["messages"])
        return {"messages": [reply]}

    def route(state: AgentState) -> Literal["tools", "finish", "repair", "nudge", "__end__"]:
        last_message = state["messages"][-1]
        if not isinstance(last_message, AIMessage):
            return END
        out_of_corrections = state["corrections"] >= MAX_CORRECTIONS
        called = [call["name"] for call in last_message.tool_calls]

        if last_message.invalid_tool_calls:
            return END if out_of_corrections else "repair"
        if any(name != ANSWER_TOOL for name in called):
            return "tools"
        if called:
            return "finish"
        return END if out_of_corrections else "nudge"

    async def run_tool(call: dict, allowed: bool) -> ToolMessage:
        """Run one tool call and wrap its result as the reply to that call."""
        if call["name"] == ANSWER_TOOL:
            content = "Not accepted while tools are running. Call TripPlan alone when done."
        elif call["name"] not in tools_by_name:
            content = f"There is no tool called {call['name']!r}."
        elif not allowed:
            content = "Tool call limit reached. Call TripPlan with your best answer."
        else:
            try:
                result = await tools_by_name[call["name"]].ainvoke(call["args"])
                content = as_text(result)
            except Exception as error:
                content = f"The tool failed ({type(error).__name__}). Carry on without it."
        return ToolMessage(content, tool_call_id=call["id"])

    async def run_tools(state: AgentState) -> dict:
        # Decide which calls may run: each real tool call uses one unit of the budget.
        budget = max_tool_calls - state["tool_calls"]
        pending = []
        allowed_count = 0
        for call in state["messages"][-1].tool_calls:
            allowed = call["name"] in tools_by_name and allowed_count < budget
            if allowed:
                allowed_count += 1
            pending.append(run_tool(call, allowed))

        # Run them all at the same time; replies come back in the same order as the calls.
        replies = await asyncio.gather(*pending)
        return {"messages": list(replies), "tool_calls": state["tool_calls"] + allowed_count}

    def finish(state: AgentState) -> dict:
        calls = state["messages"][-1].tool_calls
        try:
            plan = TripPlan.model_validate(calls[0]["args"])
        except ValidationError as error:
            feedback = f"TripPlan was invalid. Fix these errors and call it again:\n{error}"
            replies = [ToolMessage(feedback, tool_call_id=call["id"]) for call in calls]
            return {"messages": replies, "corrections": state["corrections"] + 1}
        # Answer the TripPlan call too, so a continued conversation has a complete history.
        replies = [
            ToolMessage("Plan delivered to the traveller.", tool_call_id=c["id"]) for c in calls
        ]
        return {"plan": plan, "messages": replies}

    def after_finish(state: AgentState) -> Literal["model", "__end__"]:
        if state.get("plan") is None and state["corrections"] <= MAX_CORRECTIONS:
            return "model"
        return END

    def repair(state: AgentState) -> dict:
        """Answer every call in a reply that contained a tool call we could not read."""
        last_message = state["messages"][-1]
        replies = []
        for call in last_message.invalid_tool_calls:
            reason = call.get("error") or "invalid"
            replies.append(
                ToolMessage(
                    f"This {call['name']} call could not be read ({reason}). The arguments "
                    "must be valid JSON. Keep the answer concise and call it again.",
                    tool_call_id=call["id"],
                )
            )
        for call in last_message.tool_calls:
            replies.append(
                ToolMessage("Not run: fix the invalid call first.", tool_call_id=call["id"])
            )
        return {"messages": replies, "corrections": state["corrections"] + 1}

    def nudge(state: AgentState) -> dict:
        reminder = HumanMessage("Answer by calling the TripPlan tool, not with plain text.")
        return {"messages": [reminder], "corrections": state["corrections"] + 1}

    graph = StateGraph(AgentState)
    graph.add_node("model", call_model)
    graph.add_node("tools", run_tools)
    graph.add_node("finish", finish)
    graph.add_node("repair", repair)
    graph.add_node("nudge", nudge)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", route)
    graph.add_edge("tools", "model")
    graph.add_conditional_edges("finish", after_finish)
    graph.add_edge("repair", "model")
    graph.add_edge("nudge", "model")
    return graph.compile(checkpointer=checkpointer)


async def run_agent(
    agent,
    message: str,
    today: date | None = None,
    metadata: dict[str, str] | None = None,
    thread_id: str | None = None,
    preferences: list[str] | None = None,
) -> AgentResult:
    """Run a built agent on one traveller message.

    With a thread id, the message is added to that conversation's saved history; the
    system prompt is only added when the conversation is new.
    """
    config = {
        "recursion_limit": 2 * (MAX_TOOL_CALLS + MAX_CORRECTIONS) + 10,
        "run_name": "plan_trip",
        "metadata": metadata or {},
    }
    is_new_conversation = True
    if thread_id is not None:
        config["configurable"] = {"thread_id": thread_id}
        saved = await agent.aget_state(config)
        is_new_conversation = not saved.values.get("messages")

    new_messages = [HumanMessage(message)]
    if is_new_conversation:
        new_messages.insert(0, SystemMessage(system_prompt(today or date.today(), preferences)))

    # The counters and the plan start fresh for every message; the history carries over.
    state = await agent.ainvoke(
        {"messages": new_messages, "plan": None, "tool_calls": 0, "corrections": 0},
        config=config,
    )
    return AgentResult(state.get("plan"), state["messages"], state["tool_calls"])


async def plan_trip(
    message: str,
    tools: list[BaseTool] | None = None,
    model: BaseChatModel | None = None,
    today: date | None = None,
    metadata: dict[str, str] | None = None,
    thread_id: str | None = None,
    user_id: str | None = None,
) -> AgentResult:
    """Plan a trip from one message.

    By default the tools come from the MCP server, which is started for this run and
    stopped afterwards. Tests and the evaluation's injection case pass their own tools.
    With a thread id, the conversation is saved in the database and continued on the
    next run with the same id. With a user id, the traveller's saved preferences are
    applied, and new lasting preferences in this message are saved afterwards.
    `metadata` is attached to the LangSmith trace.
    """
    async with AsyncExitStack() as stack:
        if tools is None:
            tools = await stack.enter_async_context(mcp_tools())
        checkpointer = None
        if thread_id is not None:
            checkpointer = await stack.enter_async_context(conversation_memory())
        preferences: list[str] = []
        store = None
        if user_id is not None:
            store = await stack.enter_async_context(traveller_memory())
            preferences = await recall_preferences(store, user_id)

        agent = build_agent(tools, model, checkpointer=checkpointer)
        result = await run_agent(agent, message, today, metadata, thread_id, preferences)

        # Learn lasting preferences from this message for the next conversation.
        if store is not None:
            await learn_from_message(store, user_id, message, model or get_chat_model())
        return result
