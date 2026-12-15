"""The graph's nodes and the functions that pick the next node.

A node is an async function: it reads the state, uses `runtime.context` (LLM, database,
clinic), and returns ONLY the fields it changes.
"""

import logging
from typing import Literal

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.runtime import Runtime

from clinic_agent.graph import prompts
from clinic_agent.graph.context import Context
from clinic_agent.graph.safety import sounds_like_emergency
from clinic_agent.graph.state import CallState
from clinic_agent.llm import LLMError

log = logging.getLogger(__name__)

MAX_MISSES = 2  # after this many "didn't understand" replies in a row, hand off
ROUTER_HISTORY = 6  # the router sees only the last few messages: enough context, faster


# ---------- Routing functions (no LLM, no side effects) ----------


def entry(state: CallState) -> Literal["greet", "emergency", "router"]:
    """Where each run of the graph starts."""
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


# ---------- Nodes ----------


async def greet(state: CallState, runtime: Runtime[Context]) -> dict:
    ctx = runtime.context
    # The LLM needs a user turn to answer; this one is only in the prompt, not the state.
    cue = [HumanMessage("(phone call connected)")]
    return await _speak(ctx, prompts.greet(ctx.clinic, state["lang"]), cue)


async def router(state: CallState, runtime: Runtime[Context]) -> dict:
    ctx = runtime.context
    try:
        decision = await ctx.llm.route(
            prompts.router(state["lang"]), state["messages"][-ROUTER_HISTORY:]
        )
    except LLMError as exc:
        log.warning("router failed, asking the caller again: %s", exc)
        return {"intent": "other"}
    update: dict = {"intent": decision.intent, "lang": decision.lang}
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
    return await _speak(ctx, system, state["messages"])


async def emergency(state: CallState, runtime: Runtime[Context]) -> dict:
    ctx = runtime.context
    update = await _speak(
        ctx,
        prompts.emergency(ctx.clinic, state["lang"]),
        state["messages"],
        fallback=prompts.FALLBACK_EMERGENCY,
    )
    return {**update, "intent": "emergency", "call_ended": True}


async def handoff(state: CallState, runtime: Runtime[Context]) -> dict:
    ctx = runtime.context
    update = await _speak(
        ctx, prompts.handoff(ctx.clinic, state["lang"], state["intent"]), state["messages"]
    )
    return {**update, "call_ended": True}


async def clarify(state: CallState, runtime: Runtime[Context]) -> dict:
    ctx = runtime.context
    update = await _speak(ctx, prompts.clarify(ctx.clinic, state["lang"]), state["messages"])
    return {**update, "misses": state["misses"] + 1}


# ---------- Helper ----------


async def _speak(
    ctx: Context,
    system: str,
    messages: list[AnyMessage],
    fallback: str = prompts.FALLBACK_HANDOFF,
) -> dict:
    """Ask the LLM what to say. If the LLM is down, say the fallback line instead and
    end the call (the phone line transfers it), so the caller never hears silence."""
    try:
        text = await ctx.llm.reply(system, messages)
    except LLMError as exc:
        log.error("reply failed, using fallback line: %s", exc)
        return {"messages": [AIMessage(fallback)], "call_ended": True}
    return {"messages": [AIMessage(text)]}
