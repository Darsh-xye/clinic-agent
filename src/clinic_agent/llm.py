"""The LLM: Groq, chosen for low latency on voice calls.

Two jobs:
- route(): fill in a RouteDecision (what the caller wants, which language)
- reply(): write what the agent says next

Tests use tests/stub_llm.py instead, which has the same two methods.
"""

from typing import Literal

from langchain_core.messages import AnyMessage, SystemMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

Lang = Literal["en", "hi", "hinglish"]
Intent = Literal["faq", "book", "reschedule", "cancel", "emergency", "staff", "other"]


class RouteDecision(BaseModel):
    """The form the router LLM must fill in. Groq returns exactly these two fields,
    with one of the allowed values each; anything else is rejected."""

    intent: Intent = Field(
        description=(
            "faq: a question about the clinic (timings, fees, doctors, address, payment, "
            "parking). book / reschedule / cancel: about an appointment. emergency: a "
            "medical emergency happening now. staff: wants to talk to a person. other: "
            "unclear, unrelated or empty."
        )
    )
    lang: Lang = Field(
        description=(
            "Language of the caller's latest message. en: English. hi: Hindi, or Devanagari "
            "script. hinglish: Hindi and English mixed, written in Roman script."
        )
    )


class GroqLLM:
    def __init__(self, api_key: str, model: str, timeout_s: float = 5.0) -> None:
        common = dict(model=model, api_key=api_key, timeout=timeout_s, max_retries=1)
        # Router: temperature 0, so the same sentence gets the same decision.
        self._router = ChatGroq(temperature=0, **common).with_structured_output(RouteDecision)
        # Replies: a little warmth, but still short and factual.
        self._chat = ChatGroq(temperature=0.4, **common)

    async def route(self, system: str, messages: list[AnyMessage]) -> RouteDecision:
        return await self._router.ainvoke([SystemMessage(system), *messages])

    async def reply(self, system: str, messages: list[AnyMessage]) -> str:
        message = await self._chat.ainvoke([SystemMessage(system), *messages])
        if not message.text.strip():
            raise ValueError("Groq returned an empty reply")
        return message.text.strip()
