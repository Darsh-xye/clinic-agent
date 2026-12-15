"""A stand-in LLM for tests: no network, no key, same answer every run.

Each test says what the router should decide. Replies are numbered placeholders, and
every call is recorded so tests can check what the LLM was told.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from langchain_core.messages import AnyMessage

from clinic_agent.llm.base import LLMError, RouteDecision


@dataclass
class LLMCall:
    kind: str  # "route" or "reply"
    system: str
    messages: list[AnyMessage]


@dataclass
class StubLLM:
    routes: list[RouteDecision | Exception] = field(default_factory=list)
    fail_replies: bool = False
    calls: list[LLMCall] = field(default_factory=list)

    @classmethod
    def routing(cls, *routes: RouteDecision | Exception | tuple[str, str]) -> "StubLLM":
        """StubLLM.routing(("faq", "hinglish"), ("book", "en")) is shorthand for the
        router deciding faq/hinglish on the 1st turn and book/en on the 2nd."""
        return cls(routes=list(_decisions(routes)))

    async def route(self, system: str, messages: Sequence[AnyMessage]) -> RouteDecision:
        self.calls.append(LLMCall("route", system, list(messages)))
        if not self.routes:
            raise AssertionError("StubLLM.route called more times than the test expected")
        result = self.routes.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    async def reply(self, system: str, messages: Sequence[AnyMessage]) -> str:
        self.calls.append(LLMCall("reply", system, list(messages)))
        if self.fail_replies:
            raise LLMError("stub reply failure")
        return f"reply {sum(c.kind == 'reply' for c in self.calls)}"

    @property
    def last_reply_prompt(self) -> str:
        return next(c.system for c in reversed(self.calls) if c.kind == "reply")


def _decisions(
    routes: Iterable[RouteDecision | Exception | tuple[str, str]],
) -> Iterable[RouteDecision | Exception]:
    for r in routes:
        if isinstance(r, tuple):
            intent, lang = r
            yield RouteDecision(intent=intent, lang=lang)
        else:
            yield r
