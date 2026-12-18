"""Real Groq calls: the Hinglish test set. Skipped unless GROQ_API_KEY is set.

    uv run pytest -m live -v -s

Run these after changing a prompt or the model. A failure means the prompt (or the
model) needs work, not that the graph is broken. `-s` prints how long each call took:
a whole caller turn (router + reply) should stay under about 1.5 seconds.

Groq's free tier allows about 8000 tokens a minute, so some calls wait and retry; those
show up as slow times in the output and are not the model being slow.
"""

import time
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from clinic_agent import prompts
from clinic_agent.config import get_settings
from clinic_agent.db import Clinic, Doctor
from clinic_agent.llm import GroqLLM

settings = get_settings()
KEY = settings.groq_api_key.get_secret_value() if settings.groq_api_key else ""

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not KEY, reason="GROQ_API_KEY not set"),
]

CLINIC = Clinic(
    1, "Shanti Family Clinic", "+91 79 0000 0000", "Ahmedabad", "hinglish", "Asia/Kolkata", 15
)
DOCTORS = [
    Doctor(1, "Dr. Anjali Sharma", "General Physician", 500),
    Doctor(2, "Dr. Rohan Mehta", "Pediatrician", 600),
    Doctor(3, "Dr. Priya Iyer", "Dermatologist", 800),
]
TODAY = datetime.now(ZoneInfo("Asia/Kolkata")).date()
TOMORROW = (TODAY + timedelta(days=1)).isoformat()
DAY_AFTER = (TODAY + timedelta(days=2)).isoformat()
CONFIRM_QUESTION = AIMessage("Ravi ke liye kal 10:15 baje Dr. Sharma ke saath book karun?")


@pytest.fixture
def llm():
    # More retries than the app: on the free tier the suite hits the per-minute limit.
    return GroqLLM(KEY, settings.groq_model, 15, settings.groq_reasoning_effort, max_retries=6)


async def route(llm, text, flow=None, awaiting_confirm=False, history=()):
    system = prompts.router("hinglish", TODAY, DOCTORS, flow, awaiting_confirm)
    started = time.perf_counter()
    decision = await llm.route(system, [*history, HumanMessage(text)])
    print(f"\n{(time.perf_counter() - started) * 1000:.0f} ms  {text!r} -> {decision}")
    return decision


# ---------- Intent and language ----------


@pytest.mark.parametrize(
    ("text", "intent", "lang"),
    [
        ("Dr. Sharma ki fees kitni hai?", "faq", "hinglish"),
        ("clinic Sunday ko khula hai kya?", "faq", "hinglish"),
        ("What time does the clinic open?", "faq", "en"),
        ("क्लिनिक का पता क्या है?", "faq", "hi"),
        ("kal ke liye Dr. Mehta ka appointment chahiye", "book", "hinglish"),
        ("I need to cancel my appointment", "cancel", "en"),
        ("mera appointment parso kar do", "reschedule", "hinglish"),
        ("papa gir gaye hain aur hosh nahi aa raha", "emergency", "hinglish"),
        ("receptionist se baat karao", "staff", "hinglish"),
        ("bas itna hi tha, thank you", "goodbye", "hinglish"),
        ("aaj mausam kaisa hai?", "other", "hinglish"),
    ],
)
async def test_intent_and_language(llm, text, intent, lang):
    decision = await route(llm, text)
    assert (decision.intent, decision.lang) == (intent, lang)


# ---------- Booking details ----------


async def test_everything_in_one_sentence(llm):
    d = await route(llm, "kal shaam 5 baje Dr. Sharma se milna hai, naam Ravi Patel")
    assert d.intent == "book"
    assert d.doctor == "Dr. Anjali Sharma"
    assert d.date == TOMORROW
    assert d.time == "17:00"
    assert d.patient_name and "Ravi" in d.patient_name


@pytest.mark.parametrize(
    ("text", "doctor"),
    [
        ("bachche ko bukhar hai, bachchon ke doctor chahiye", "Dr. Rohan Mehta"),
        ("skin pe rash hai, skin wale doctor se milna hai", "Dr. Priya Iyer"),
        ("Mehta sir ka appointment", "Dr. Rohan Mehta"),
    ],
)
async def test_doctor_from_name_or_need(llm, text, doctor):
    d = await route(llm, text, flow="book")
    assert d.doctor == doctor


async def test_parso_subah(llm):
    d = await route(llm, "parso subah", flow="book")
    assert d.date == DAY_AFTER
    assert d.part_of_day == "morning"


async def test_next_weekday(llm):
    d = await route(llm, "agle Thursday ko", flow="book")
    days_ahead = (3 - TODAY.weekday()) % 7 or 7
    expected = TODAY + timedelta(days=days_ahead)
    # "agle Thursday" can mean the coming one or the one after: both are fine.
    assert date.fromisoformat(d.date) in (expected, expected + timedelta(days=7))


async def test_choosing_an_offered_slot(llm):
    offer = AIMessage("Kal Dr. Sharma ke paas 10 baje, 10:15 aur 10:30 khali hai. Kaunsa chalega?")
    d = await route(llm, "10:15 wala", flow="book", history=[offer])
    assert d.intent == "book"
    assert d.time == "10:15"


# ---------- Confirming ----------


@pytest.mark.parametrize("text", ["haan ji", "haan kar do", "yes please", "theek hai"])
async def test_yes(llm, text):
    d = await route(llm, text, flow="book", awaiting_confirm=True, history=[CONFIRM_QUESTION])
    assert d.confirms is True


async def test_no_with_a_new_time(llm):
    d = await route(
        llm, "nahi, 11 baje kar do", flow="book", awaiting_confirm=True, history=[CONFIRM_QUESTION]
    )
    assert d.confirms is False
    assert d.time == "11:00"


# ---------- Replies ----------


async def test_greeting_is_short_and_names_the_clinic(llm):
    started = time.perf_counter()
    text = await llm.reply(
        prompts.greet(CLINIC, "hinglish"), [HumanMessage("(phone call connected)")]
    )
    print(f"\n{(time.perf_counter() - started) * 1000:.0f} ms  greeting: {text}")
    assert "Shanti" in text
    assert len(text) < 300
