"""The LangGraph agent, top to bottom: state → context → routing → nodes → wiring.

    START ─► entry ─┬─ no messages yet ──────► greet ──────────────────────► END
                    ├─ emergency keywords ───► emergency ──────────────────► END
                    └─ otherwise ───► router ─┬─► faq ──────────────────────► END
                                              ├─► emergency ────────────────► END
                                              ├─► handoff ──────────────────► END
                                              └─► clarify ──────────────────► END

The graph runs once per caller turn and stops at END to wait for the caller.
"""

import logging
from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.runtime import Runtime

from clinic_agent import prompts
from clinic_agent.db import Clinic, Database
from clinic_agent.llm import Intent, Lang
from clinic_agent.safety import sounds_like_emergency

log = logging.getLogger(__name__)

MAX_MISSES = 2  # after this many "didn't understand" replies in a row, hand off
ROUTER_HISTORY = 6  # the router sees only the last few messages: enough context, faster


# ---------- State: the call's memory, saved after every turn ----------


class CallState(TypedDict):
    # add_messages APPENDS new messages instead of replacing the list.
    messages: Annotated[list[AnyMessage], add_messages]
    call_id: str  # also the checkpointer's thread_id
    caller_phone: str | None  # caller ID from the phone line (used from Phase 2)
    lang: Lang  # language to reply in; follows the caller
    intent: Intent | None  # what the router decided for the latest turn
    misses: int  # turns in a row the agent couldn't understand
    call_ended: bool  # True after emergency or handoff


def new_call(call_id: str, caller_phone: str | None, lang: Lang) -> CallState:
    return CallState(
        messages=[],
        call_id=call_id,
        caller_phone=caller_phone,
        lang=lang,
        intent=None,
        misses=0,
        call_ended=False,
    )


# ---------- Context: what nodes use but don't remember (never saved) ----------


@dataclass(frozen=True)
class Context:
    llm: Any  # GroqLLM in the app, StubLLM in tests
    db: Database
    clinic: Clinic  # loaded once when the call starts


# ---------- Routing: pick the next node (plain Python, no LLM) ----------


def entry(state: CallState) -> Literal["greet", "emergency", "router"]:
    if not state["messages"]:
        return "greet"  # call just connected
    last = state["messages"][-1]
    if isinstance(last, HumanMessage) and sounds_like_emergency(last.text):
        return "emergency"  # safety net: skip the router entirely
    return "router"


def after_router(state: CallState) -> Literal["faq", "emergency", "handoff", "clarify"]:
    match state["intent"]:
        case "faq":
            return "faq"
        case "emergency":
            return "emergency"
        case "book" | "reschedule" | "cancel" | "staff":
            return "handoff"  # booking flow arrives in Phase 2
        case _:
            return "clarify" if state["misses"] < MAX_MISSES else "handoff"


# ---------- Nodes: read the state, return only what changed ----------


async def greet(state: CallState, runtime: Runtime[Context]) -> dict:
    ctx = runtime.context
    # The LLM needs a user turn to answer; this one is only in the prompt, not the state.
    cue = [HumanMessage("(phone call connected)")]
    return await speak(ctx, prompts.greet(ctx.clinic, state["lang"]), cue)


async def router(state: CallState, runtime: Runtime[Context]) -> dict:
    ctx = runtime.context
    try:
        decision = await ctx.llm.route(
            prompts.router(state["lang"]), state["messages"][-ROUTER_HISTORY:]
        )
    except Exception as exc:
        log.warning("router failed, asking the caller again: %s", exc)
        return {"intent": "other"}
    update = {"intent": decision.intent, "lang": decision.lang}
    if decision.intent != "other":
        update["misses"] = 0
    return update


async def faq(state: CallState, runtime: Runtime[Context]) -> dict:
    ctx = runtime.context
    clinic_id = ctx.clinic.id
    system = prompts.faq(
        ctx.clinic,
        state["lang"],
        doctors=await ctx.db.list_doctors(clinic_id),
        hours=await ctx.db.doctor_hours(clinic_id),
        facts=await ctx.db.list_faq(clinic_id),
    )
    return await speak(ctx, system, state["messages"])


async def emergency(state: CallState, runtime: Runtime[Context]) -> dict:
    ctx = runtime.context
    system = prompts.emergency(ctx.clinic, state["lang"])
    update = await speak(ctx, system, state["messages"], fallback=prompts.FALLBACK_EMERGENCY)
    return {**update, "intent": "emergency", "call_ended": True}


async def handoff(state: CallState, runtime: Runtime[Context]) -> dict:
    ctx = runtime.context
    system = prompts.handoff(ctx.clinic, state["lang"], state["intent"])
    update = await speak(ctx, system, state["messages"])
    return {**update, "call_ended": True}


async def clarify(state: CallState, runtime: Runtime[Context]) -> dict:
    ctx = runtime.context
    update = await speak(ctx, prompts.clarify(ctx.clinic, state["lang"]), state["messages"])
    return {**update, "misses": state["misses"] + 1}


async def speak(
    ctx: Context, system: str, messages: list[AnyMessage], fallback=prompts.FALLBACK_HANDOFF
) -> dict:
    """Ask the LLM what to say. If the LLM is down, say the fallback line and end the
    call (the phone line transfers it), so the caller never hears silence."""
    try:
        text = await ctx.llm.reply(system, messages)
    except Exception as exc:
        log.error("reply failed, using fallback line: %s", exc)
        return {"messages": [AIMessage(fallback)], "call_ended": True}
    return {"messages": [AIMessage(text)]}


# ---------- Wiring ----------


def build_graph():
    graph = StateGraph(CallState, context_schema=Context)

    graph.add_node("greet", greet)
    graph.add_node("router", router)
    graph.add_node("faq", faq)
    graph.add_node("emergency", emergency)
    graph.add_node("handoff", handoff)
    graph.add_node("clarify", clarify)

    graph.add_conditional_edges(START, entry, ["greet", "emergency", "router"])
    graph.add_conditional_edges("router", after_router, ["faq", "emergency", "handoff", "clarify"])
    for node in ["greet", "faq", "emergency", "handoff", "clarify"]:
        graph.add_edge(node, END)

    # Saves CallState after every run, keyed by thread_id (= call_id).
    # In memory for now; Postgres in Phase 2.
    return graph.compile(checkpointer=InMemorySaver())
