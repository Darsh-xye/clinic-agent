"""Async Postgres access.

Graph nodes get a `Database` through LangGraph's runtime context, so they never open
connections themselves and tests can pass in their own instance.
"""

from dataclasses import dataclass
from datetime import datetime, time
from types import TracebackType
from typing import TYPE_CHECKING, Self

from psycopg.errors import UniqueViolation
from psycopg.rows import class_row
from psycopg_pool import AsyncConnectionPool

if TYPE_CHECKING:
    from clinic_agent.rag import Section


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


@dataclass(frozen=True)
class Booking:
    id: int
    doctor_id: int
    doctor_name: str
    patient_name: str
    slot_start: datetime


@dataclass(frozen=True)
class Chunk:
    """One section of a clinic document, as stored in doc_chunks."""

    id: int
    doc_id: str
    doc_title: str
    section: str
    lang: str
    content: str

    @property
    def text(self) -> str:
        return f"{self.doc_title}\n{self.section}\n{self.content}"


def last_10_digits(phone: str) -> str:
    """Phone numbers are compared on their last 10 digits, so "+91 98000 00001",
    "09800000001" and "9800000001" are the same caller."""
    return "".join(c for c in phone if c.isdigit())[-10:]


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

    # ---------- Documents (RAG) ----------

    async def run_script(self, sql: str) -> None:
        """Run several SQL statements at once (used for the idempotent 003_rag.sql)."""
        async with self._pool.connection() as conn:
            await conn.execute(sql)

    async def chunk_hashes(self, clinic_id: int) -> dict[tuple[str, str], str]:
        """{(doc_id, section): content_hash} for every stored chunk of the clinic."""
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT doc_id, section, content_hash FROM doc_chunks WHERE clinic_id = %s",
                (clinic_id,),
            )
            return {(d, s): h for d, s, h in await cur.fetchall()}

    async def save_chunk(
        self, clinic_id: int, s: "Section", content_hash: str, embedding: list[float]
    ) -> None:
        """Insert the section, or update it if (doc_id, section) is already stored."""
        async with self._pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO doc_chunks (clinic_id, doc_id, doc_title, doc_type, lang, section,
                                        position, content, content_hash, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
                ON CONFLICT (clinic_id, doc_id, section) DO UPDATE SET
                    doc_title = EXCLUDED.doc_title, doc_type = EXCLUDED.doc_type,
                    lang = EXCLUDED.lang, position = EXCLUDED.position,
                    content = EXCLUDED.content, content_hash = EXCLUDED.content_hash,
                    embedding = EXCLUDED.embedding, updated_at = now()
                """,
                (
                    clinic_id,
                    s.doc_id,
                    s.doc_title,
                    s.doc_type,
                    s.lang,
                    s.section,
                    s.position,
                    s.content,
                    content_hash,
                    _vector(embedding),
                ),
            )

    async def delete_chunks_except(self, clinic_id: int, keep: set[tuple[str, str]]) -> int:
        """Delete the clinic's chunks whose (doc_id, section) is not in `keep`."""
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                DELETE FROM doc_chunks
                WHERE clinic_id = %s
                  AND (doc_id, section) NOT IN (SELECT * FROM unnest(%s::text[], %s::text[]))
                """,
                (clinic_id, [d for d, _ in keep], [s for _, s in keep]),
            )
            return cur.rowcount

    async def vector_search(
        self, clinic_id: int, embedding: list[float], limit: int
    ) -> list[Chunk]:
        """Nearest chunks by cosine distance (<=>), closest first."""
        async with self._pool.connection() as conn:
            cur = conn.cursor(row_factory=class_row(Chunk))
            await cur.execute(
                f"""
                SELECT {_CHUNK_COLUMNS} FROM doc_chunks WHERE clinic_id = %s
                ORDER BY embedding <=> %s::vector LIMIT %s
                """,
                (clinic_id, _vector(embedding), limit),
            )
            return await cur.fetchall()

    async def text_search(
        self, clinic_id: int, query: str, limit: int, stopwords: list[str]
    ) -> list[Chunk]:
        """Full-text search: any of the query's words (OR, not AND: spoken questions are
        short and rarely share every word with a document), best ts_rank_cd first."""
        async with self._pool.connection() as conn:
            cur = conn.cursor(row_factory=class_row(Chunk))
            await cur.execute(
                f"""
                WITH q AS (
                    SELECT to_tsquery('simple', string_agg(quote_literal(word), ' | ')) AS query
                    FROM unnest(tsvector_to_array(to_tsvector('simple', %s))) AS word
                    WHERE word <> ALL(%s::text[])
                )
                SELECT {_CHUNK_COLUMNS} FROM doc_chunks, q
                WHERE clinic_id = %s AND q.query IS NOT NULL AND tsv @@ q.query
                ORDER BY ts_rank_cd(tsv, q.query) DESC, id LIMIT %s
                """,
                (query, stopwords, clinic_id, limit),
            )
            return await cur.fetchall()

    # ---------- Bookings ----------

    async def booked_slots(self, doctor_id: int, start: datetime, end: datetime) -> set[datetime]:
        """Start times of the doctor's confirmed bookings between start and end."""
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT slot_start FROM bookings
                WHERE doctor_id = %s AND status = 'confirmed'
                  AND slot_start >= %s AND slot_start < %s
                """,
                (doctor_id, start, end),
            )
            return {row[0] for row in await cur.fetchall()}

    async def create_booking(
        self,
        clinic_id: int,
        doctor_id: int,
        patient_name: str,
        patient_phone: str,
        slot_start: datetime,
        call_id: str,
    ) -> int | None:
        """Returns the new booking's id, or None if someone else just took the slot."""
        async with self._pool.connection() as conn:
            try:
                cur = await conn.execute(
                    """
                    INSERT INTO bookings
                        (clinic_id, doctor_id, patient_name, patient_phone, slot_start, call_id)
                    VALUES (%s, %s, %s, %s, %s, %s) RETURNING id
                    """,
                    (clinic_id, doctor_id, patient_name, patient_phone, slot_start, call_id),
                )
            except UniqueViolation:  # the bookings_one_per_slot index said no
                return None
            return (await cur.fetchone())[0]

    async def find_bookings(self, clinic_id: int, phone: str, after: datetime) -> list[Booking]:
        """Confirmed bookings made with this phone number, starting after `after`."""
        async with self._pool.connection() as conn:
            cur = conn.cursor(row_factory=class_row(Booking))
            await cur.execute(
                r"""
                SELECT b.id, b.doctor_id, d.name AS doctor_name, b.patient_name, b.slot_start
                FROM bookings b JOIN doctors d ON d.id = b.doctor_id
                WHERE b.clinic_id = %s AND b.status = 'confirmed' AND b.slot_start > %s
                  AND right(regexp_replace(b.patient_phone, '\D', '', 'g'), 10) = %s
                ORDER BY b.slot_start
                """,
                (clinic_id, after, last_10_digits(phone)),
            )
            return await cur.fetchall()

    async def move_booking(self, booking_id: int, slot_start: datetime) -> bool:
        """Reschedule. False if the new slot was just taken."""
        async with self._pool.connection() as conn:
            try:
                await conn.execute(
                    "UPDATE bookings SET slot_start = %s, updated_at = now() WHERE id = %s",
                    (slot_start, booking_id),
                )
            except UniqueViolation:
                return False
            return True

    async def cancel_booking(self, booking_id: int) -> None:
        async with self._pool.connection() as conn:
            await conn.execute(
                "UPDATE bookings SET status = 'cancelled', updated_at = now() WHERE id = %s",
                (booking_id,),
            )


_CHUNK_COLUMNS = "id, doc_id, doc_title, section, lang, content"


def _vector(values: list[float]) -> str:
    """pgvector's text form, '[0.1,0.2,...]': cast with ::vector in the query."""
    return "[" + ",".join(f"{v:.7f}" for v in values) + "]"
