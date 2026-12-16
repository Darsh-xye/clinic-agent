"""Booking rules in plain Python: no LLM, no LangGraph.

graph.py's nodes use these to:
- read_details(): turn the router's RouteDecision into booking fields in the state
- next_step():    decide which booking node runs next
- free_slots():   work out free slots from doctor_schedule minus bookings
- pick_slots():   choose which 3 slots to offer
"""

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from clinic_agent.db import Clinic, Database
from clinic_agent.llm import RouteDecision

MAX_DAYS_AHEAD = 30  # furthest date a caller can book
SLOTS_TO_OFFER = 3
MIN_NOTICE = timedelta(minutes=30)  # no booking for a slot starting sooner than this
PARTS_OF_DAY = {"morning": (0, 12), "afternoon": (12, 17), "evening": (17, 24)}

# The booking fields of CallState, empty. A new booking starts from this.
EMPTY_BOOKING = {
    "flow": None,  # "book" | "reschedule" | "cancel" | None
    "patient_name": None,
    "doctor_id": None,
    "doctor_name": None,
    "date": None,  # "YYYY-MM-DD"
    "time": None,  # "HH:MM" the caller asked for
    "part_of_day": None,  # "morning" | "afternoon" | "evening"
    "offered": [],  # slots offered, ISO datetimes
    "chosen": None,  # slot to confirm, ISO datetime
    "booking_id": None,  # existing booking, for reschedule / cancel
    "old_booking": None,  # that booking described in words, for the LLM
    "awaiting_confirm": False,  # we asked "confirm karun?" and wait for the answer
    "confirmed": None,  # the answer: True / False, None if nothing was asked
    "note": None,  # something the next reply must mention, e.g. "that slot was just taken"
}


def now(clinic: Clinic) -> datetime:
    """The clinic's current time. Tests replace this to fix the date."""
    return datetime.now(ZoneInfo(clinic.timezone))


async def read_details(state: dict, decision: RouteDecision, db: Database, clinic: Clinic) -> dict:
    """Copy the booking details the router heard into state fields, checking them."""
    update: dict = {"note": None, "confirmed": None}

    # Starting a new task (or switching from booking to cancelling): clear the old form.
    if decision.intent in ("book", "reschedule", "cancel") and decision.intent != state["flow"]:
        update.update(EMPTY_BOOKING, flow=decision.intent)

    if decision.patient_name:
        update["patient_name"] = decision.patient_name
    if decision.phone:
        update["caller_phone"] = decision.phone

    if decision.doctor:
        found = await db.find_doctors(clinic.id, decision.doctor)
        if len(found) == 1:
            update["doctor_id"], update["doctor_name"] = found[0].id, found[0].name
            update["offered"], update["chosen"] = [], None
        else:
            update["note"] = f'The caller asked for "{decision.doctor}": no such doctor here.'

    if decision.date:
        today = now(clinic).date()
        try:
            day = date.fromisoformat(decision.date)
        except ValueError:
            day = None
        if day and day < today:
            update["note"] = "The caller asked for a date that has already passed."
        elif day and day > today + timedelta(days=MAX_DAYS_AHEAD):
            update["note"] = f"Appointments can be booked only up to {MAX_DAYS_AHEAD} days ahead."
        elif day:
            update["date"] = day.isoformat()
            update["offered"], update["chosen"] = [], None

    if decision.time and _valid_time(decision.time):
        update["time"], update["chosen"] = decision.time, None
    if decision.part_of_day:
        update["part_of_day"] = decision.part_of_day

    # The answer to "confirm karun?"
    if state["awaiting_confirm"]:
        update["awaiting_confirm"] = False
        update["confirmed"] = decision.confirms is True
        if not update["confirmed"] and state["flow"] != "cancel":
            update["chosen"] = None  # "nahi, 5 baje wala": offer again
    return update


def missing_details(state: dict) -> list[str]:
    """What we still need to ask for before we can offer slots."""
    missing = []
    if state["flow"] == "book":
        if not state["doctor_id"]:
            missing.append("which doctor")
        if not state["patient_name"]:
            missing.append("the patient's name")
        if not state["caller_phone"]:
            missing.append("a phone number")
    if not state["date"]:
        missing.append("which date")
    return missing


def next_step(state: dict) -> str:
    """Which booking node runs next, from what the state already has."""
    flow = state["flow"]
    if state["confirmed"] or (state["confirmed"] is False and flow == "cancel"):
        return "finish_booking"
    if flow in ("reschedule", "cancel") and not state["booking_id"]:
        return "find_booking"
    if flow == "cancel":
        return "ask_confirm"
    if missing_details(state):
        return "collect"
    if state["chosen"]:
        return "ask_confirm"
    return "offer_slots"


async def free_slots(db: Database, clinic: Clinic, doctor_id: int, day: date) -> list[datetime]:
    """Free slots on a day: the doctor's hours, cut into slots, minus booked ones."""
    tz = ZoneInfo(clinic.timezone)
    step = timedelta(minutes=clinic.slot_minutes)
    day_start = datetime.combine(day, time(0), tz)
    hours = (await db.doctor_hours(clinic.id)).get(doctor_id, [])
    taken = await db.booked_slots(doctor_id, day_start, day_start + timedelta(days=1))
    earliest = now(clinic) + MIN_NOTICE

    slots = []
    for weekday, start, end in hours:
        if weekday != day.weekday():
            continue
        slot, end_at = datetime.combine(day, start, tz), datetime.combine(day, end, tz)
        while slot + step <= end_at:
            if slot not in taken and slot >= earliest:
                slots.append(slot)
            slot += step
    return sorted(slots)


def pick_slots(slots: list[datetime], wanted_time: str | None, part: str | None) -> list[datetime]:
    """Up to 3 slots to offer: in the part of day asked for, closest to the time asked."""
    if part:
        start_hour, end_hour = PARTS_OF_DAY[part]
        in_part = [s for s in slots if start_hour <= s.hour < end_hour]
        slots = in_part or slots
    if wanted_time:
        hour, minute = map(int, wanted_time.split(":"))
        slots = sorted(slots, key=lambda s: abs((s.hour - hour) * 60 + s.minute - minute))
    return sorted(slots[:SLOTS_TO_OFFER])


def say_day(day: date) -> str:
    return f"{day:%A} {day.day} {day:%B}"  # "Tuesday 17 December"


def say_slot(slot: datetime, clinic: Clinic) -> str:
    """A slot the way the LLM should say it, in the clinic's time zone."""
    slot = slot.astimezone(ZoneInfo(clinic.timezone))
    return f"{say_day(slot.date())}, {slot:%I:%M %p}".replace(", 0", ", ")  # "..., 9:15 AM"


def _valid_time(text: str) -> bool:
    try:
        time.fromisoformat(text)
    except ValueError:
        return False
    return True
