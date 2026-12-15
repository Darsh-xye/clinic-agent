"""Async Postgres access.

Graph nodes get a `Database` through LangGraph's runtime context (Phase 1, PR 2), so
they never open connections themselves and tests can pass in their own instance.
"""

from dataclasses import dataclass
from datetime import time
from types import TracebackType
from typing import Self

from psycopg.rows import class_row
from psycopg_pool import AsyncConnectionPool


@dataclass(frozen=True)
class Clinic:
    id: int
    name: str
    phone: str
    address: str
    default_lang: str
    timezone: str
    slot_minutes: int


@dataclass(frozen=True)
class Doctor:
    id: int
    name: str
    specialty: str
    fee_inr: int


class Database:
    """A small pool of connections plus the queries the agent needs.

    Use it as `async with Database(url) as db: ...`, or call open() / close().
    """

    def __init__(self, url: str, *, max_size: int = 5) -> None:
        self._pool = AsyncConnectionPool(url, min_size=1, max_size=max_size, open=False)

    async def open(self, wait_s: float = 10.0) -> None:
        await self._pool.open(wait=True, timeout=wait_s)

    async def close(self) -> None:
        await self._pool.close()

    async def __aenter__(self) -> Self:
        await self.open()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    async def get_clinic(self, clinic_id: int) -> Clinic | None:
        async with self._pool.connection() as conn:
            cur = conn.cursor(row_factory=class_row(Clinic))
            await cur.execute(
                """
                SELECT id, name, phone, address, default_lang, timezone, slot_minutes
                FROM clinics WHERE id = %s
                """,
                (clinic_id,),
            )
            return await cur.fetchone()

    async def list_doctors(self, clinic_id: int) -> list[Doctor]:
        async with self._pool.connection() as conn:
            cur = conn.cursor(row_factory=class_row(Doctor))
            await cur.execute(
                """
                SELECT id, name, specialty, fee_inr
                FROM doctors WHERE clinic_id = %s AND active
                ORDER BY id
                """,
                (clinic_id,),
            )
            return await cur.fetchall()

    async def find_doctors(self, clinic_id: int, name: str) -> list[Doctor]:
        """Active doctors whose name contains `name`, ignoring case ("sharma" finds
        "Dr. Anjali Sharma"). Can return several; the caller decides what to ask."""
        async with self._pool.connection() as conn:
            cur = conn.cursor(row_factory=class_row(Doctor))
            await cur.execute(
                """
                SELECT id, name, specialty, fee_inr
                FROM doctors
                WHERE clinic_id = %s AND active AND strpos(lower(name), lower(%s)) > 0
                ORDER BY id
                """,
                (clinic_id, name.strip()),
            )
            return await cur.fetchall()

    async def get_faq(self, clinic_id: int, topic: str) -> str | None:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT fact FROM clinic_faq WHERE clinic_id = %s AND topic = %s",
                (clinic_id, topic),
            )
            row = await cur.fetchone()
            return row[0] if row else None

    async def doctor_hours(self, clinic_id: int) -> dict[int, list[tuple[int, time, time]]]:
        """Weekly hours per doctor: {doctor_id: [(weekday, start, end), ...]},
        weekday 0 = Monday."""
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT s.doctor_id, s.weekday, s.start_time, s.end_time
                FROM doctor_schedule s JOIN doctors d ON d.id = s.doctor_id
                WHERE d.clinic_id = %s AND d.active
                ORDER BY s.doctor_id, s.weekday, s.start_time
                """,
                (clinic_id,),
            )
            hours: dict[int, list[tuple[int, time, time]]] = {}
            for doctor_id, weekday, start, end in await cur.fetchall():
                hours.setdefault(doctor_id, []).append((weekday, start, end))
            return hours

    async def list_faq(self, clinic_id: int) -> dict[str, str]:
        """Every FAQ fact for the clinic, as {topic: fact}."""
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT topic, fact FROM clinic_faq WHERE clinic_id = %s ORDER BY topic",
                (clinic_id,),
            )
            return dict(await cur.fetchall())
