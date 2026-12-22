"""The LangGraph agent, top to bottom: state → context → routing → nodes → wiring.

    START ─► entry ─┬─ no messages yet ─────► greet ─────────────────────────► END
                    ├─ emergency keywords ──► emergency ─────────────────────► END
                    └─ otherwise ──► router ─┬─► faq / handoff / clarify /
                                             │   emergency / goodbye ───────► END
                                             └─► booking nodes (below)

    Booking (each step can take several caller turns):

    router ─► find_booking ─► collect ─► offer_slots ─► ask_confirm ─► confirm ──┐
              reschedule or   asks for   free slots     reads back     waits for  │
              cancel only     what's     from the DB    the details    "haan"     │
                              missing                                             │
    finish_booking ◄── router ◄───────────────────────────────────────────────────┘
    (saves it)

The graph runs once per caller turn and stops at END (or at interrupt()) to wait.
"""

import asyncio
import logging
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.runtime import Runtime
from langgraph.types import interrupt

from clinic_agent import booking, intent_model, prompts
from clinic_agent.db import Clinic, Database
from clinic_agent.llm import Intent, Lang
from clinic_agent.safety import sounds_like_emergency

log = logging.getLogger(__name__)

MAX_MISSES = 2  # after this many "didn't understand" replies in a row, hand off
ROUTER_HISTORY = 8  # the router sees only the last few messages: enough context, faster


# ---------- State: the call's memory, saved after every turn ----------


class CallState(TypedDict):
    # add_messages APPENDS new messages instead of replacing the list.
    messages: Annotated[list[AnyMessage], add_messages]
    call_id: str  # also the checkpointer's thread_id
    caller_phone: str | None  # caller ID from the phone line, or the number they said
    lang: Lang  # language to reply in; follows the caller
    intent: Intent | None  # what the router decided for the latest turn
    misses: int  # turns in a row the agent couldn't understand
    call_ended: bool  # True after emergency, handoff or goodbye
    search_query: str | None  # router's English search query for an FAQ turn
    sources: list[str]  # document ids the last FAQ answer used (citations)

    # The booking form: see booking.EMPTY_BOOKING for what each field means.
    flow: str | None
    patient_name: str | None
    doctor_id: int | None
    doctor_name: str | None
    date: str | None
    time: str | None
    part_of_day: str | None
    offered: list[str]
    chosen: str | None
    booking_id: int | None
    old_booking: str | None
    awaiting_confirm: bool
    confirmed: bool | None
    note: str | None


def new_call(call_id: str, caller_phone: str | None, lang: Lang) -> CallState:
    return CallState(
        messages=[],
        call_id=call_id,
        caller_phone=caller_phone,
        lang=lang,
        intent=None,
        misses=0,
        call_ended=False,
        search_query=None,
        sources=[],
        **booking.EMPTY_BOOKING,
    )


# ---------- Context: what nodes use but don't remember (never saved) ----------


@dataclass(frozen=True)
class Context:
    llm: Any  # GroqLLM in the app, StubLLM in tests
    db: Database
    clinic: Clinic  # loaded once when the call starts
    retriever: Any = None  # rag.Retriever; None = FAQ from SQL facts only (no documents)
    intent_model: Any = None  # intent_model.IntentClassifier; None = LLM router only
    intent_threshold: float = 1.0  # fast path only at or above this confidence


# ---------- Routing: pick the next node (plain Python, no LLM) ----------


def entry(state: CallState) -> Literal["greet", "emergency", "router"]:
    if not state["messages"]:
        return "greet"  # call just connected
    last = state["messages"][-1]
    if isinstance(last, HumanMessage) and sounds_like_emergency(last.text):
        return "emergency"  # safety net: skip the router entirely
    return "router"


def after_router(state: CallState) -> str:
    match state["intent"]:
        case "faq":
            return "faq"
        case "emergency":
            return "emergency"
        case "staff":
            return "handoff"
        case "goodbye":
            return "goodbye"
        case "book" | "reschedule" | "cancel":
            return booking.next_step(state)
        case _ if state["flow"]:
            return booking.next_step(state)  # probably answering a booking question
        case _:
            return "clarify" if state["misses"] < MAX_MISSES else "handoff"


def after_find_booking(state: CallState) -> str:
    return booking.next_step(state) if state["booking_id"] else END


def after_offer_slots(state: CallState) -> str:
    # offer_slots skips speaking when the exact time asked for is free.
    return "ask_confirm" if state["chosen"] else END


def after_finish_booking(state: CallState) -> str:
    # The slot was taken while the caller was deciding: offer other times.
    return "offer_slots" if state["flow"] else END


# ---------- Nodes: read the state, return only what changed ----------


async def greet(state: CallState, runtime: Runtime[Context]) -> dict:
    ctx = runtime.context
    # The LLM needs a user turn to answer; this one is only in the prompt, not the state.
    cue = [HumanMessage("(phone call connected)")]
    return await speak(ctx, prompts.greet(ctx.clinic, state["lang"]), cue)


async def router(state: CallState, runtime: Runtime[Context]) -> dict:
    ctx = runtime.context
    if ctx.intent_model is not None:
        # Fast path: a confident small model handles emergency / staff / goodbye alone.
        text = state["messages"][-1].text
        intent, confidence = await asyncio.to_thread(ctx.intent_model.predict, text)
        if intent_model.fast_path(intent, confidence, ctx.intent_threshold, state):
            lang = intent_model.guess_lang(text, state["lang"])
            return {"intent": intent, "lang": lang, "search_query": None, "misses": 0}
    system = prompts.router(
        state["lang"],
        today=booking.now(ctx.clinic).date(),
        doctors=await ctx.db.list_doctors(ctx.clinic.id),
        flow=state["flow"],
        awaiting_confirm=state["awaiting_confirm"],
    )
    try:
        decision = await ctx.llm.route(system, state["messages"][-ROUTER_HISTORY:])
    except Exception as exc:
        log.warning("router failed, asking the caller again: %s", exc)
        return {"intent": "other"}

    update = {
        "intent": decision.intent,
        "lang": decision.lang,
        "search_query": decision.search_query,
    }
    if decision.intent != "other":
        update["misses"] = 0
    update |= await booking.read_details(state, decision, ctx.db, ctx.clinic)
    return update


async def faq(state: CallState, runtime: Runtime[Context]) -> dict:
    """Answer a question about the clinic. Runs only after both emergency checks (the
    keyword check in entry() and the router), so nothing retrieved can change routing."""
    ctx = runtime.context
    clinic_id = ctx.clinic.id
    if ctx.retriever is not None:
        return await faq_from_documents(state, ctx)
    system = prompts.faq(
        ctx.clinic,
        state["lang"],
        doctors=await ctx.db.list_doctors(clinic_id),
        hours=await ctx.db.doctor_hours(clinic_id),
        facts=await ctx.db.list_faq(clinic_id),
    )
    return await speak(ctx, system, state["messages"])


async def faq_from_documents(state: CallState, ctx: Context) -> dict:
    """RAG: search the documents, then answer from them and the SQL facts, with sources."""
    question = state["messages"][-1].text
    query = ctx.retriever.query_for(question, state["search_query"])
    try:
        found = await ctx.retriever.search(ctx.clinic.id, query)
        chunks = found.chunks
    except Exception as exc:  # search down: answer from the SQL facts alone
        log.error("document search failed: %s", exc)
        chunks = []
    system = prompts.faq_rag(
        ctx.clinic,
        state["lang"],
        doctors=await ctx.db.list_doctors(ctx.clinic.id),
        hours=await ctx.db.doctor_hours(ctx.clinic.id),
        chunks=chunks,
    )
    try:
        # The reminder goes after the conversation: without it, a Hinglish greeting
        # earlier in the call pulls English answers into Hinglish.
        reminder = SystemMessage(prompts.language_rule(state["lang"]))
        result = await ctx.llm.answer(system, [*state["messages"], reminder])
    except Exception as exc:
        log.error("answer failed, using fallback line: %s", exc)
        return {"messages": [AIMessage(prompts.FALLBACK_HANDOFF)], "call_ended": True}
    # Keep only sources that were actually shown to the LLM: no invented citations.
    shown = {c.doc_id for c in chunks} | {prompts.CLINIC_RECORDS}
    sources = list(dict.fromkeys(s for s in result.sources if s in shown))
    return {"messages": [AIMessage(result.answer)], "sources": sources}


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


async def goodbye(state: CallState, runtime: Runtime[Context]) -> dict:
    ctx = runtime.context
    update = await speak(ctx, prompts.goodbye(ctx.clinic, state["lang"]), state["messages"])
    return {**update, "call_ended": True}


# ---------- Booking nodes ----------


async def find_booking(state: CallState, runtime: Runtime[Context]) -> dict:
    """Reschedule / cancel: find the caller's booking by phone number."""
    ctx = runtime.context
    phone = state["caller_phone"]
    if not phone:
        situation = "Ask for the phone number the appointment was booked with."
    else:
        found = await ctx.db.find_bookings(ctx.clinic.id, phone, booking.now(ctx.clinic))
        # Several bookings: keep the ones with the doctor the caller mentioned.
        if len(found) > 1 and state["doctor_id"]:
            found = [b for b in found if b.doctor_id == state["doctor_id"]] or found

        if len(found) == 1:
            b = found[0]
            when = booking.say_slot(b.slot_start, ctx.clinic)
            return {
                "booking_id": b.id,
                "doctor_id": b.doctor_id,
                "doctor_name": b.doctor_name,
                "patient_name": b.patient_name,
                "old_booking": f"{b.patient_name} with {b.doctor_name} on {when}",
            }
        if not found:
            situation = (
                f"There is no upcoming appointment for the number {phone}. Ask for the "
                "number the appointment was booked with."
            )
        else:
            listed = "; ".join(
                f"{b.doctor_name} on {booking.say_slot(b.slot_start, ctx.clinic)}" for b in found
            )
            situation = f"They have several appointments: {listed}. Ask which one."
    prompt = prompts.find_booking(ctx.clinic, state["lang"], state["flow"], situation)
    return await speak(ctx, prompt, state["messages"])


async def collect(state: CallState, runtime: Runtime[Context]) -> dict:
    """Ask for whatever the booking still needs: doctor, name, phone, date."""
    ctx = runtime.context
    missing = booking.missing_details(state)
    prompt = prompts.collect(ctx.clinic, state["lang"], state["flow"], missing, state["note"])
    return await speak(ctx, prompt, state["messages"])


async def offer_slots(state: CallState, runtime: Runtime[Context]) -> dict:
    """Find free slots on the chosen date and offer up to three."""
    ctx = runtime.context
    day = date.fromisoformat(state["date"])
    slots = await booking.free_slots(ctx.db, ctx.clinic, state["doctor_id"], day)
    note = state["note"]

    # The exact time asked for is free: no need to offer, go straight to confirming.
    if state["time"]:
        exact = [s for s in slots if f"{s:%H:%M}" == state["time"]]
        if exact:
            return {"chosen": exact[0].isoformat(), "offered": []}
        note = note or f"{state['time']} is not free on {booking.say_day(day)}."

    # Nothing free that day: try the next days.
    if not slots:
        for days_later in range(1, 15):
            next_day = day + timedelta(days=days_later)
            slots = await booking.free_slots(ctx.db, ctx.clinic, state["doctor_id"], next_day)
            if slots:
                note = f"Nothing is free on {booking.say_day(day)}; these are on the next free day."
                day = next_day
                break
    if not slots:
        prompt = prompts.no_slots(ctx.clinic, state["lang"], state["doctor_name"])
        return {**await speak(ctx, prompt, state["messages"]), **booking.EMPTY_BOOKING}

    picks = booking.pick_slots(slots, state["time"], state["part_of_day"])
    prompt = prompts.offer_slots(
        ctx.clinic,
        state["lang"],
        state["doctor_name"],
        [booking.say_slot(s, ctx.clinic) for s in picks],
        note,
    )
    update = await speak(ctx, prompt, state["messages"])
    return {**update, "date": day.isoformat(), "offered": [s.isoformat() for s in picks]}


async def ask_confirm(state: CallState, runtime: Runtime[Context]) -> dict:
    """Read the details back and ask "confirm karun?"."""
    ctx = runtime.context
    if state["flow"] == "cancel":
        details = state["old_booking"]
    else:
        slot = booking.say_slot(datetime.fromisoformat(state["chosen"]), ctx.clinic)
        details = f"{state['patient_name']} with {state['doctor_name']} on {slot}"
        if state["flow"] == "reschedule":
            details = f"from {state['old_booking']} to {slot}"
    prompt = prompts.ask_confirm(ctx.clinic, state["lang"], state["flow"], details)
    return {**await speak(ctx, prompt, state["messages"]), "awaiting_confirm": True}


async def confirm(state: CallState, runtime: Runtime[Context]) -> dict:
    """Pause the graph until the caller answers.

    interrupt() stops the run here and saves the state. The next caller message
    resumes the graph at this exact spot (Call.say does that with Command(resume=...)),
    and interrupt() returns that message. The router then reads it as yes / no.

    On resume LangGraph runs this node again from the top, so nothing may happen
    before interrupt() that shouldn't happen twice.
    """
    answer = interrupt("waiting for the caller to confirm")
    return {"messages": [HumanMessage(answer)]}


async def finish_booking(state: CallState, runtime: Runtime[Context]) -> dict:
    """Save the booking / reschedule / cancellation, then tell the caller."""
    ctx = runtime.context
    flow = state["flow"]

    if not state["confirmed"]:  # only reached for a cancel the caller said no to
        done = "The caller decided not to cancel; the appointment stays as it is."
    elif flow == "cancel":
        await ctx.db.cancel_booking(state["booking_id"])
        done = f"Cancelled: {state['old_booking']}."
    else:
        slot = datetime.fromisoformat(state["chosen"])
        if flow == "book":
            saved = await ctx.db.create_booking(
                ctx.clinic.id,
                state["doctor_id"],
                state["patient_name"],
                state["caller_phone"],
                slot,
                state["call_id"],
            )
        else:
            saved = await ctx.db.move_booking(state["booking_id"], slot)
        if not saved:  # someone else took the slot a moment ago
            note = "Sorry: that time was just booked by someone else. Offer other times."
            return {"chosen": None, "confirmed": None, "time": None, "note": note}
        what = "Booked" if flow == "book" else "Moved the appointment to"
        when = booking.say_slot(slot, ctx.clinic)
        done = f"{what}: {state['patient_name']} with {state['doctor_name']} on {when}."

    prompt = prompts.booking_done(ctx.clinic, state["lang"], done)
    return {**await speak(ctx, prompt, state["messages"]), **booking.EMPTY_BOOKING}


# ---------- Helper ----------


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

BOOKING_NODES = ["find_booking", "collect", "offer_slots", "ask_confirm", "finish_booking"]


def build_graph(checkpointer=None):
    """checkpointer: where state is saved between turns. In memory by default (tests);
    the terminal chat passes a Postgres one so calls survive a restart."""
    graph = StateGraph(CallState, context_schema=Context)

    for node in [greet, router, faq, emergency, handoff, clarify, goodbye]:
        graph.add_node(node.__name__, node)
    for node in [find_booking, collect, offer_slots, ask_confirm, confirm, finish_booking]:
        graph.add_node(node.__name__, node)

    graph.add_conditional_edges(START, entry, ["greet", "emergency", "router"])
    graph.add_conditional_edges(
        "router",
        after_router,
        ["faq", "emergency", "handoff", "clarify", "goodbye", *BOOKING_NODES],
    )
    graph.add_conditional_edges("find_booking", after_find_booking, [*BOOKING_NODES, END])
    graph.add_conditional_edges("offer_slots", after_offer_slots, ["ask_confirm", END])
    graph.add_edge("ask_confirm", "confirm")
    graph.add_conditional_edges("confirm", entry, ["emergency", "router"])
    graph.add_conditional_edges("finish_booking", after_finish_booking, ["offer_slots", END])
    for node in ["greet", "faq", "emergency", "handoff", "clarify", "goodbye", "collect"]:
        graph.add_edge(node, END)

    return graph.compile(checkpointer=checkpointer or InMemorySaver())
