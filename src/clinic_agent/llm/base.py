"""What the graph needs from an LLM, independent of the provider.

Nodes only ever talk to the `LLM` protocol, so the app can pass in Groq and tests can
pass in a stub, and the graph code doesn't change.
"""

from collections.abc import Sequence
from typing import Literal, Protocol

from langchain_core.messages import AnyMessage
from pydantic import BaseModel, Field

Lang = Literal["en", "hi", "hinglish"]
Intent = Literal["faq", "book", "reschedule", "cancel", "emergency", "staff", "other"]


class RouteDecision(BaseModel):
    """The router's answer. The LLM must fill exactly these fields."""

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


class LLMError(Exception):
    """The LLM call failed: timeout, network, bad output or provider error."""


class LLM(Protocol):
    async def route(self, system: str, messages: Sequence[AnyMessage]) -> RouteDecision:
        """Classify the caller's latest turn. Raises LLMError on failure."""
        ...

    async def reply(self, system: str, messages: Sequence[AnyMessage]) -> str:
        """Write what the agent says next. Raises LLMError on failure."""
        ...
