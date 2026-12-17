"""Test doubles shared by the test files: a scripted chat model and tool-call helpers."""

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class ScriptedModel(BaseChatModel):
    """Returns the scripted replies in order and records the tools bound for each call."""

    replies: list[AIMessage]
    bound: list[list[str]] = []
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: list[Any], **kwargs: Any):
        names = [getattr(t, "name", None) or t.__name__ for t in tools]
        return _Bound(self, names)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        reply = self.replies[self.calls]
        self.calls += 1
        return ChatResult(generations=[ChatGeneration(message=reply)])


class _Bound:
    def __init__(self, model: ScriptedModel, names: list[str]) -> None:
        self.model, self.names = model, names

    def invoke(self, messages):
        self.model.bound.append(self.names)
        return self.model.invoke(messages)

    async def ainvoke(self, messages):
        self.model.bound.append(self.names)
        return await self.model.ainvoke(messages)


def call(name: str, args: dict, n: int = 1) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"call-{name}-{n}"}])
