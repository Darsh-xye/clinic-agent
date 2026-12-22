"""The LLM: Groq, chosen for low latency on voice calls.

Two jobs:
- route(): fill in a RouteDecision (what the caller wants, language, booking details)
- reply(): write what the agent says next
- answer(): an FAQ answer from retrieved documents, with the sources it used

Tests use tests/stub_llm.py instead, which has the same two methods.
"""

from typing import Literal

from langchain_core.messages import AnyMessage, SystemMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

Lang = Literal["en", "hi", "hinglish"]
Intent = Literal["faq", "book", "reschedule", "cancel", "emergency", "staff", "goodbye", "other"]


class RouteDecision(BaseModel):
    """The form the router LLM must fill in: what the caller wants, which language,
    and any booking details they mentioned. Groq must return these fields with
    allowed values; anything else is rejected."""

    intent: Intent = Field(
        description=(
            "faq: a question about the clinic (timings, fees, doctors, address, payment, "
            "parking, policies, insurance, lab tests, preparation, vaccines). "
            "book / reschedule / cancel: about an appointment, including answering "
            "the receptionist's questions while booking. emergency: a medical emergency "
            "happening now. staff: wants to talk to a person. goodbye: wants to end the call. "
            "other: unclear, unrelated or empty."
        )
    )
    lang: Lang = Field(
        description=(
            "Language of the caller's latest message, decided by the script. en: only "
            "English words. hi: written in Devanagari letters. hinglish: Hindi words written "
            "in Roman (English) letters, with or without English words mixed in."
        )
    )

    # Booking details: only what the caller said in this conversation, else null.
    patient_name: str | None = Field(None, description="Patient's name, if said.")
    doctor: str | None = Field(
        None, description="The doctor they want, copied exactly from the clinic's doctor list."
    )
    date: str | None = Field(None, description="Appointment date as YYYY-MM-DD.")
    time: str | None = Field(None, description="Exact time asked for or chosen, as 24-hour HH:MM.")
    part_of_day: Literal["morning", "afternoon", "evening"] | None = Field(
        None, description="If they gave only a part of the day: subah, dopahar, shaam."
    )
    phone: str | None = Field(None, description="Phone number, if they said one.")
    confirms: bool | None = Field(
        None,
        description=(
            "Only when the receptionist just asked them to confirm: true if they agree "
            "(haan, ji, yes, theek hai), false if they don't."
        ),
    )
    search_query: str | None = Field(
        None,
        description=(
            "Only for faq: the question as a short, complete English search query, with "
            "references to earlier turns filled in."
        ),
    )


class RagAnswer(BaseModel):
    """The faq node's answer when it uses retrieved documents."""

    answer: str = Field(
        description=(
            "What to say to the caller: short and spoken, in the language the instructions "
            "name, also when you don't know the answer."
        )
    )
    sources: list[str] = Field(
        default_factory=list,
        description="ids of the clinic records and documents the answer uses.",
    )
    answerable: bool = Field(
        description="false if the records and documents don't contain the answer."
    )


class GroqLLM:
    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_s: float = 5.0,
        reasoning_effort: str | None = None,
        max_retries: int = 1,
    ) -> None:
        common = dict(model=model, api_key=api_key, timeout=timeout_s, max_retries=max_retries)
        # gpt-oss models think before answering; "low" keeps that short, so calls stay fast.
        if reasoning_effort:
            common["reasoning_effort"] = reasoning_effort
        # Router: temperature 0, so the same sentence gets the same decision.
        self._router = ChatGroq(temperature=0, **common).with_structured_output(RouteDecision)
        # Replies: a little warmth, but still short and factual.
        self._chat = ChatGroq(temperature=0.4, **common)
        # FAQ answers from documents: low temperature, structured, so sources can be checked.
        self._answer = ChatGroq(temperature=0.1, **common).with_structured_output(RagAnswer)

    async def route(self, system: str, messages: list[AnyMessage]) -> RouteDecision:
        return await self._router.ainvoke([SystemMessage(system), *messages])

    async def reply(self, system: str, messages: list[AnyMessage]) -> str:
        message = await self._chat.ainvoke([SystemMessage(system), *messages])
        if not message.text.strip():
            raise ValueError("Groq returned an empty reply")
        return message.text.strip()

    async def answer(self, system: str, messages: list[AnyMessage]) -> RagAnswer:
        result = await self._answer.ainvoke([SystemMessage(system), *messages])
        if not result.answer.strip():
            raise ValueError("Groq returned an empty answer")
        return result
