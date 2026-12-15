from datetime import datetime
from zoneinfo import ZoneInfo

import psycopg
import pytest

pytestmark = pytest.mark.db

CLINIC = 1
IST = ZoneInfo("Asia/Kolkata")


async def test_seed_clinic_is_loaded(db):
    clinic = await db.get_clinic(CLINIC)
    assert clinic is not None
    assert clinic.name == "Shanti Family Clinic"
    assert clinic.default_lang == "hinglish"
    assert clinic.timezone == "Asia/Kolkata"


async def test_unknown_clinic_returns_none(db):
    assert await db.get_clinic(999) is None


async def test_list_doctors(db):
    doctors = await db.list_doctors(CLINIC)
    assert [d.name for d in doctors] == [
        "Dr. Anjali Sharma",
        "Dr. Rohan Mehta",
        "Dr. Priya Iyer",
    ]
    assert doctors[0].fee_inr == 500


@pytest.mark.parametrize("spoken", ["Sharma", "sharma", "  SHARMA ", "anjali"])
async def test_find_doctor_by_part_of_name(db, spoken):
    found = await db.find_doctors(CLINIC, spoken)
    assert [d.name for d in found] == ["Dr. Anjali Sharma"]


async def test_find_doctor_treats_wildcards_as_text(db):
    # "%" must not match everyone, as it would with LIKE.
    assert await db.find_doctors(CLINIC, "%") == []


async def test_find_unknown_doctor(db):
    assert await db.find_doctors(CLINIC, "Kapoor") == []


async def test_get_faq(db):
    assert "Monday to Saturday" in await db.get_faq(CLINIC, "hours")
    assert await db.get_faq(CLINIC, "no-such-topic") is None


# --- Booking rules enforced by the database itself (used from Phase 2) ---

INSERT_BOOKING = """
    INSERT INTO bookings (clinic_id, doctor_id, patient_name, patient_phone, slot_start)
    VALUES (1, 1, %s, %s, %s) RETURNING id
"""
SLOT = datetime(2027, 1, 4, 10, 0, tzinfo=IST)  # a Monday morning


async def test_same_slot_cannot_be_booked_twice(conn):
    await conn.execute(INSERT_BOOKING, ("Ravi", "+919800000001", SLOT))

    with pytest.raises(psycopg.errors.UniqueViolation):
        # Nested transaction = savepoint, so the outer test transaction survives the error.
        async with conn.transaction():
            await conn.execute(INSERT_BOOKING, ("Meena", "+919800000002", SLOT))


async def test_cancelled_slot_can_be_booked_again(conn):
    cur = await conn.execute(INSERT_BOOKING, ("Ravi", "+919800000001", SLOT))
    (booking_id,) = await cur.fetchone()
    await conn.execute("UPDATE bookings SET status = 'cancelled' WHERE id = %s", (booking_id,))

    await conn.execute(INSERT_BOOKING, ("Meena", "+919800000002", SLOT))


async def test_same_time_with_another_doctor_is_fine(conn):
    await conn.execute(INSERT_BOOKING, ("Ravi", "+919800000001", SLOT))
    await conn.execute(
        """
        INSERT INTO bookings (clinic_id, doctor_id, patient_name, patient_phone, slot_start)
        VALUES (1, 2, 'Meena', '+919800000002', %s)
        """,
        (SLOT,),
    )


async def test_list_faq(db):
    facts = await db.list_faq(CLINIC)
    assert set(facts) == {"address", "hours", "parking", "payment"}


async def test_doctor_hours(db):
    hours = await db.doctor_hours(CLINIC)
    assert set(hours) == {1, 2, 3}
    # Dr. Iyer: Tue and Thu evenings
    assert [(day, f"{start:%H:%M}") for day, start, _ in hours[3]] == [(1, "16:00"), (3, "16:00")]
