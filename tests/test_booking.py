"""Booking, rescheduling and cancelling, with the stub LLM and the real Postgres.

The clock is fixed at Monday 4 January 2027, 9:00 AM, so "tomorrow" is always
Tuesday 5 January. Bookings made here have call ids starting with "test-" and are
deleted before and after each test.
"""

from datetime import datetime
from zoneinfo import ZoneInfo

import psycopg
import pytest
from stub_llm import StubLLM

from clinic_agent import booking
from clinic_agent.call import Call
from clinic_agent.graph import Context, build_graph
from clinic_agent.llm import RouteDecision

pytestmark = pytest.mark.db

IST = ZoneInfo("Asia/Kolkata")
NOW = datetime(2027, 1, 4, 9, 0, tzinfo=IST)  # a Monday
PHONE = "+919800000001"
SHARMA = "Dr. Anjali Sharma"  # Mon-Sat 10-13, Mon-Fri 17-20
IYER = "Dr. Priya Iyer"  # Tue and Thu 16-19


def R(intent, **details):
    """What the router decides on one turn."""
    return RouteDecision(intent=intent, lang="hinglish", **details)


@pytest.fixture(autouse=True)
def fixed_clock(monkeypatch):
    monkeypatch.setattr(booking, "now", lambda clinic: NOW)


@pytest.fixture
async def clean(postgres_url):
    async def delete_test_bookings():
        async with await psycopg.AsyncConnection.connect(postgres_url, autocommit=True) as conn:
            await conn.execute("DELETE FROM bookings WHERE call_id LIKE 'test-%'")

    await delete_test_bookings()
    yield
    await delete_test_bookings()


async def start_call(db, llm, phone=PHONE) -> Call:
    clinic = await db.get_clinic(1)
    call = Call(build_graph(), Context(llm=llm, db=db, clinic=clinic), "test-call", phone)
    await call.start()
    return call


async def existing_booking(db, slot: datetime, doctor_id=1) -> int:
    return await db.create_booking(1, doctor_id, "Ravi", PHONE, slot, "test-seed")


async def bookings_for(db, phone=PHONE):
    return await db.find_bookings(1, phone, NOW)


# ---------- Booking ----------


async def test_full_booking(db, clean):
    llm = StubLLM(
        R("book"),
        R("book", doctor=SHARMA, date="2027-01-05", patient_name="Ravi"),
        R("book", time="10:15"),
        R("book", confirms=True),
    )
    call = await start_call(db, llm)

    await call.say("appointment chahiye")
    assert call.state["flow"] == "book"
    assert "which doctor" in llm.last_reply_prompt
    assert "the patient's name" in llm.last_reply_prompt

    await call.say("Dr. Sharma, kal, naam Ravi")
    assert call.state["offered"] == [
        "2027-01-05T10:00:00+05:30",
        "2027-01-05T10:15:00+05:30",
        "2027-01-05T10:30:00+05:30",
    ]
    assert "Tuesday 5 January, 10:00 AM" in llm.last_reply_prompt

    await call.say("10:15 wala")
    assert call.state["awaiting_confirm"]
    assert "Ravi with Dr. Anjali Sharma on Tuesday 5 January, 10:15 AM" in llm.last_reply_prompt

    await call.say("haan")
    assert "Booked: Ravi with Dr. Anjali Sharma" in llm.last_reply_prompt
    assert call.state["flow"] is None
    assert not call.ended  # "anything else?"

    [saved] = await bookings_for(db)
    assert saved.slot_start == datetime(2027, 1, 5, 10, 15, tzinfo=IST)
    assert saved.patient_name == "Ravi"


async def test_exact_free_time_skips_offering(db, clean):
    llm = StubLLM(R("book", doctor=SHARMA, date="2027-01-05", time="17:00", patient_name="Meena"))
    call = await start_call(db, llm)

    await call.say("kal shaam 5 baje Dr. Sharma, naam Meena")

    assert call.state["chosen"] == "2027-01-05T17:00:00+05:30"
    assert call.state["awaiting_confirm"]  # paused at interrupt(), waiting for "haan"


async def test_no_at_confirm_with_a_new_time(db, clean):
    llm = StubLLM(
        R("book", doctor=SHARMA, date="2027-01-05", time="10:00", patient_name="Ravi"),
        R("book", confirms=False, time="10:30"),
        R("book", confirms=True),
    )
    call = await start_call(db, llm)
    await call.say("kal 10 baje Dr. Sharma, Ravi")

    await call.say("nahi, 10:30 kar do")
    assert call.state["chosen"] == "2027-01-05T10:30:00+05:30"
    assert call.state["awaiting_confirm"]

    await call.say("haan")
    [saved] = await bookings_for(db)
    assert saved.slot_start.astimezone(IST).hour == 10
    assert saved.slot_start.astimezone(IST).minute == 30


async def test_slot_taken_while_deciding(db, clean):
    llm = StubLLM(
        R("book", doctor=SHARMA, date="2027-01-05", time="10:00", patient_name="Ravi"),
        R("book", confirms=True),
    )
    call = await start_call(db, llm, phone="+919800000002")
    await call.say("kal 10 baje Dr. Sharma, Ravi")

    # Someone else books 10:00 before the caller says "haan".
    await existing_booking(db, datetime(2027, 1, 5, 10, 0, tzinfo=IST))
    await call.say("haan")

    assert "just booked by someone else" in llm.last_reply_prompt
    assert "10:15 AM" in llm.last_reply_prompt  # other times offered
    assert await bookings_for(db, "+919800000002") == []


async def test_doctor_not_in_that_day_offers_next_free_day(db, clean):
    llm = StubLLM(R("book", doctor=IYER, date="2027-01-04", patient_name="Ravi"))
    call = await start_call(db, llm)

    await call.say("aaj Dr. Iyer")

    assert call.state["date"] == "2027-01-05"  # Iyer sits Tuesdays
    assert "Nothing is free on Monday 4 January" in llm.last_reply_prompt
    assert "Tuesday 5 January, 4:00 PM" in llm.last_reply_prompt


async def test_past_date_is_refused(db, clean):
    llm = StubLLM(R("book", doctor=SHARMA, date="2026-12-01", patient_name="Ravi"))
    call = await start_call(db, llm)

    await call.say("1 December ko")

    assert call.state["date"] is None
    assert "already passed" in llm.last_reply_prompt
    assert "which date" in llm.last_reply_prompt


async def test_unknown_doctor(db, clean):
    llm = StubLLM(R("book", doctor="Dr. Kapoor"))
    call = await start_call(db, llm)

    await call.say("Dr. Kapoor se milna hai")

    assert call.state["doctor_id"] is None
    assert '"Dr. Kapoor": no such doctor' in llm.last_reply_prompt


async def test_no_caller_id_asks_for_phone(db, clean):
    llm = StubLLM(R("book", doctor=SHARMA, date="2027-01-05", patient_name="Ravi"))
    call = await start_call(db, llm, phone=None)

    await call.say("kal Dr. Sharma, Ravi")

    assert "a phone number" in llm.last_reply_prompt


async def test_faq_in_the_middle_keeps_the_booking(db, clean):
    llm = StubLLM(R("book", doctor=SHARMA), R("faq"), R("book", date="2027-01-05"))
    call = await start_call(db, llm)
    await call.say("Dr. Sharma ka appointment")

    await call.say("unki fees kitni hai?")
    assert call.state["flow"] == "book"
    assert call.state["doctor_name"] == SHARMA

    await call.say("kal")
    assert call.state["date"] == "2027-01-05"


async def test_emergency_while_confirming(db, clean):
    llm = StubLLM(R("book", doctor=SHARMA, date="2027-01-05", time="10:00", patient_name="Ravi"))
    call = await start_call(db, llm)
    await call.say("kal 10 baje Dr. Sharma, Ravi")

    await call.say("ruko, papa ko saans nahi aa rahi")

    assert call.state["intent"] == "emergency"
    assert call.ended
    assert await bookings_for(db) == []


# ---------- Reschedule ----------


async def test_reschedule(db, clean):
    await existing_booking(db, datetime(2027, 1, 5, 10, 0, tzinfo=IST))
    llm = StubLLM(
        R("reschedule"),
        R("reschedule", date="2027-01-06"),
        R("reschedule", time="17:00"),
        R("reschedule", confirms=True),
    )
    call = await start_call(db, llm)

    await call.say("mera appointment aage karna hai")
    assert call.state["old_booking"] == "Ravi with Dr. Anjali Sharma on Tuesday 5 January, 10:00 AM"
    assert "which date" in llm.last_reply_prompt

    await call.say("parso")
    assert "Wednesday 6 January" in llm.last_reply_prompt

    await call.say("shaam 5 baje")
    assert "to Wednesday 6 January, 5:00 PM" in llm.last_reply_prompt

    await call.say("haan")
    [moved] = await bookings_for(db)
    assert moved.slot_start == datetime(2027, 1, 6, 17, 0, tzinfo=IST)


async def test_reschedule_with_no_booking(db, clean):
    llm = StubLLM(R("reschedule"))
    call = await start_call(db, llm, phone="+919811111111")

    await call.say("appointment badalna hai")

    assert "no upcoming appointment for the number +919811111111" in llm.last_reply_prompt
    assert call.state["booking_id"] is None


# ---------- Cancel ----------


async def test_cancel(db, clean):
    await existing_booking(db, datetime(2027, 1, 5, 10, 0, tzinfo=IST))
    llm = StubLLM(R("cancel"), R("cancel", confirms=True))
    call = await start_call(db, llm)

    await call.say("appointment cancel karna hai")
    assert (
        "cancel" in llm.last_reply_prompt and "Tuesday 5 January, 10:00 AM" in llm.last_reply_prompt
    )

    await call.say("haan")
    assert "Cancelled" in llm.last_reply_prompt
    assert await bookings_for(db) == []


async def test_cancel_declined_keeps_the_booking(db, clean):
    await existing_booking(db, datetime(2027, 1, 5, 10, 0, tzinfo=IST))
    llm = StubLLM(R("cancel"), R("cancel", confirms=False))
    call = await start_call(db, llm)

    await call.say("cancel karna hai")
    await call.say("nahi rehne do")

    assert "decided not to cancel" in llm.last_reply_prompt
    assert len(await bookings_for(db)) == 1


# ---------- Goodbye ----------


async def test_goodbye_ends_the_call(db, clean):
    llm = StubLLM(R("goodbye"))
    call = await start_call(db, llm)

    await call.say("bas itna hi, thank you")

    assert call.ended


# ---------- Slot picking (no database) ----------


def test_pick_slots_by_part_of_day_and_time():
    day = [datetime(2027, 1, 5, h, m, tzinfo=IST) for h in (10, 11, 17, 18) for m in (0, 30)]

    assert [s.hour for s in booking.pick_slots(day, None, "evening")] == [17, 17, 18]
    picked = booking.pick_slots(day, "11:10", None)
    assert [(s.hour, s.minute) for s in picked] == [(10, 30), (11, 0), (11, 30)]


# ---------- Saved in Postgres, as in the terminal chat ----------


async def test_booking_with_postgres_checkpointer(db, clean, postgres_url):
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

    llm = StubLLM(
        R("book", doctor=SHARMA, date="2027-01-05", time="10:00", patient_name="Ravi"),
        R("book", confirms=True),
    )
    async with AsyncPostgresSaver.from_conn_string(postgres_url) as checkpointer:
        await checkpointer.setup()
        clinic = await db.get_clinic(1)
        context = Context(llm=llm, db=db, clinic=clinic)
        call_id = f"test-pg-{datetime.now().timestamp()}"
        call = Call(build_graph(checkpointer), context, call_id, PHONE)
        await call.start()
        await call.say("kal 10 baje Dr. Sharma, Ravi")

        # A new Call object for the same call id picks up the paused confirm step
        # from Postgres, as if the app had restarted.
        same_call = Call(build_graph(checkpointer), context, call_id, PHONE)
        await same_call.say("haan")

    assert len(await bookings_for(db)) == 1
