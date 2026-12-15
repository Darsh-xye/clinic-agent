"""CallState: everything the agent remembers during one phone call.

Nodes return only the fields they change; LangGraph merges that into the state.
`messages` is special: its reducer, add_messages, APPENDS new messages instead of
replacing the list. The checkpointer saves this state after every turn under the
call's thread_id, so the next turn continues from here.

Clinic data (doctors, facts, bookings) is not here: it lives in Postgres.
"""

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from clinic_agent.llm import Intent, Lang


class CallState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]  # the whole conversation
    call_id: str  # also the checkpointer's thread_id
    caller_phone: str | None  # caller ID from the phone line (used from Phase 2)
    lang: Lang  # language to reply in; follows the caller
    intent: Intent | None  # what the router decided for the latest turn
    misses: int  # turns in a row the agent couldn't understand
    call_ended: bool  # True after emergency or handoff: the phone line hangs up / transfers


def new_call(call_id: str, caller_phone: str | None, lang: Lang) -> CallState:
    """The state a call starts with, before the greeting."""
    return CallState(
        messages=[],
        call_id=call_id,
        caller_phone=caller_phone,
        lang=lang,
        intent=None,
        misses=0,
        call_ended=False,
    )
