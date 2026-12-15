"""The real LLM: Groq, chosen for low latency on voice calls."""

from collections.abc import Sequence

from langchain_core.messages import AnyMessage, SystemMessage
from langchain_groq import ChatGroq

from clinic_agent.llm.base import LLMError, RouteDecision


class GroqLLM:
    def __init__(self, api_key: str, model: str, timeout_s: float = 5.0) -> None:
        common = dict(model=model, api_key=api_key, timeout=timeout_s, max_retries=1)
        # Router: temperature 0, so the same sentence gets the same decision.
        # with_structured_output makes Groq return JSON matching RouteDecision.
        self._router = ChatGroq(temperature=0, **common).with_structured_output(RouteDecision)
        # Replies: a little warmth, but still short and factual.
        self._chat = ChatGroq(temperature=0.4, **common)

    async def route(self, system: str, messages: Sequence[AnyMessage]) -> RouteDecision:
        try:
            decision = await self._router.ainvoke([SystemMessage(system), *messages])
        except Exception as exc:
            raise LLMError(f"router call failed: {exc}") from exc
        if not isinstance(decision, RouteDecision):
            raise LLMError(f"router returned {type(decision).__name__}, not RouteDecision")
        return decision

    async def reply(self, system: str, messages: Sequence[AnyMessage]) -> str:
        try:
            message = await self._chat.ainvoke([SystemMessage(system), *messages])
        except Exception as exc:
            raise LLMError(f"reply call failed: {exc}") from exc
        text = message.text.strip() if hasattr(message, "text") else str(message.content)
        if not text:
            raise LLMError("reply was empty")
        return text
