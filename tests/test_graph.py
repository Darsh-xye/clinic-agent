"""Graph tests with the stub LLM and in-memory clinic data: no Postgres, no API key.

Each test scripts what the router decides, then checks which node ran, what the state
holds, and what the LLM was told.
"""

from datetime import time

import pytest

from clinic_agent.call import Call
from clinic_agent.db import Clinic, Doctor
from clinic_agent.graph import prompts
from clinic_agent.graph.builder import build_graph
from clinic_agent.graph.context import Context
from clinic_agent.llm import LLMError
from clinic_agent.llm.stub import StubLLM

CLINIC = Clinic(
    id=1,
    name="Shanti Family Clinic",
    phone="+91 79 0000 0000",
    address="12 Lake View Road, Ahmedabad",
    default_lang="hinglish",
    timezone="Asia/Kolkata",
    slot_minutes=15,
)


class FakeClinicData:
    async def list_doctors(self, clinic_id):
        return [Doctor(1, "Dr. Anjali Sharma", "General Physician", 500)]

    async def doctor_hours(self, clinic_id):
        return {1: [(0, time(10), time(13))]}

    async def list_faq(self, clinic_id):
        return {"hours": "Open Monday to Saturday, 10 AM to 1 PM."}


@pytest.fixture
def graph():
    return build_graph()


async def started_call(graph, llm, call_id="call-1") -> Call:
    call = Call(graph, Context(llm=llm, db=FakeClinicData(), clinic=CLINIC), call_id)
    await call.start()
    return call


def replies(llm: StubLLM) -> list[str]:
    return [c.system for c in llm.calls if c.kind == "reply"]


# ---------- greet ----------


async def test_greeting_is_written_by_the_llm(graph):
    llm = StubLLM()
    call = await started_call(graph, llm)

    assert call.state["messages"][-1].text == "reply 1"
    assert "Shanti Family Clinic" in llm.last_reply_prompt
    assert "Hinglish" in llm.last_reply_prompt  # clinic's default language
    assert [c.kind for c in llm.calls] == ["reply"]  # no router before the caller speaks


# ---------- faq ----------


async def test_faq_answers_from_database_facts(graph):
    llm = StubLLM.routing(("faq", "hinglish"))
    call = await started_call(graph, llm)

    answer = await call.say("Dr. Sharma ki fees kitni hai?")

    assert answer == "reply 2"
    prompt = llm.last_reply_prompt
    assert "Dr. Anjali Sharma" in prompt and "500 rupees" in prompt
    assert "Mon 10:00-13:00" in prompt
    assert "Open Monday to Saturday" in prompt
    assert call.state["intent"] == "faq"
    assert not call.ended


async def test_reply_follows_the_callers_language(graph):
    llm = StubLLM.routing(("faq", "en"))
    call = await started_call(graph, llm)

    await call.say("What are your timings?")

    assert call.state["lang"] == "en"
    assert "Reply in simple spoken English" in llm.last_reply_prompt


async def test_conversation_continues_over_several_turns(graph):
    llm = StubLLM.routing(("faq", "hinglish"), ("faq", "hinglish"))
    call = await started_call(graph, llm)

    await call.say("fees kitni hai?")
    await call.say("aur timing?")

    # greeting + 2 x (caller + agent)
    assert len(call.state["messages"]) == 5
    # the router saw the earlier turns too
    router_input = [c for c in llm.calls if c.kind == "route"][-1].messages
    assert [m.text for m in router_input if m.type == "human"] == ["fees kitni hai?", "aur timing?"]


# ---------- emergency ----------


async def test_router_can_detect_emergency(graph):
    llm = StubLLM.routing(("emergency", "hinglish"))
    call = await started_call(graph, llm)

    await call.say("mere papa gir gaye aur uth nahi rahe")

    assert call.state["intent"] == "emergency"
    assert "108" in llm.last_reply_prompt
    assert call.ended


async def test_emergency_keywords_skip_the_router(graph):
    llm = StubLLM()  # no routes scripted: the router must not be called
    call = await started_call(graph, llm)

    await call.say("papa ko saans nahi aa rahi")

    assert [c.kind for c in llm.calls] == ["reply", "reply"]
    assert call.state["intent"] == "emergency"
    assert call.ended


async def test_emergency_still_answered_when_llm_is_down(graph):
    llm = StubLLM()
    call = await started_call(graph, llm)
    llm.fail_replies = True

    answer = await call.say("chest me dard ho raha hai")

    assert answer == prompts.FALLBACK_EMERGENCY
    assert call.ended


# ---------- handoff ----------


@pytest.mark.parametrize("intent", ["book", "reschedule", "cancel", "staff"])
async def test_handoff_intents_go_to_front_desk(graph, intent):
    llm = StubLLM.routing((intent, "hinglish"))
    call = await started_call(graph, llm)

    await call.say("...")

    assert "connecting them to the front desk" in llm.last_reply_prompt
    assert call.ended


async def test_say_after_call_ended_is_an_error(graph):
    llm = StubLLM.routing(("staff", "en"))
    call = await started_call(graph, llm)
    await call.say("let me talk to someone")

    with pytest.raises(RuntimeError):
        await call.say("hello?")


# ---------- clarify ----------


async def test_unclear_turns_ask_again_then_hand_off(graph):
    llm = StubLLM.routing(("other", "hinglish"), ("other", "hinglish"), ("other", "hinglish"))
    call = await started_call(graph, llm)

    await call.say("hmm")
    assert "say it again" in llm.last_reply_prompt
    assert call.state["misses"] == 1

    await call.say("woh...")
    assert call.state["misses"] == 2
    assert not call.ended

    await call.say("kya?")
    assert "connecting them to the front desk" in llm.last_reply_prompt
    assert call.ended


async def test_understood_turn_resets_misses(graph):
    llm = StubLLM.routing(("other", "hinglish"), ("faq", "hinglish"))
    call = await started_call(graph, llm)

    await call.say("hmm")
    await call.say("timing kya hai?")

    assert call.state["misses"] == 0


async def test_router_failure_asks_caller_again(graph):
    llm = StubLLM.routing(LLMError("timeout"))
    call = await started_call(graph, llm)

    await call.say("fees?")

    assert call.state["intent"] == "other"
    assert call.state["misses"] == 1
    assert not call.ended


async def test_llm_down_gives_fallback_and_transfers(graph):
    llm = StubLLM.routing(("faq", "hinglish"))
    call = await started_call(graph, llm)
    llm.fail_replies = True

    answer = await call.say("fees kitni hai?")

    assert answer == prompts.FALLBACK_HANDOFF
    assert call.ended


# ---------- memory per call ----------


async def test_each_call_has_its_own_memory(graph):
    llm = StubLLM.routing(("faq", "hinglish"))
    first = await started_call(graph, llm, call_id="call-A")
    await first.say("fees kitni hai?")

    second = await started_call(graph, StubLLM(), call_id="call-B")

    assert len(first.state["messages"]) == 3
    assert len(second.state["messages"]) == 1  # only its own greeting


# ---------- with the real database ----------


@pytest.mark.db
async def test_faq_with_real_database(graph, db):
    llm = StubLLM.routing(("faq", "hinglish"))
    clinic = await db.get_clinic(1)
    call = Call(graph, Context(llm=llm, db=db, clinic=clinic), "call-db")
    await call.start()

    await call.say("Dr. Iyer kab baithti hain?")

    prompt = llm.last_reply_prompt
    assert "Dr. Priya Iyer, Dermatologist, consultation fee 800 rupees" in prompt
    assert "Tue 16:00-19:00; Thu 16:00-19:00" in prompt
    assert "UPI" in prompt
