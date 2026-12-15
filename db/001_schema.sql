-- Clinic receptionist schema.
-- Phase 1 reads clinics, doctors and clinic_faq. doctor_schedule and bookings are
-- created now so the schema is settled early; the booking flow uses them in Phase 2.

-- pgvector: FAQ embeddings arrive in Phase 3. Enabling it now checks the image is right.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE clinics (
    id            SERIAL PRIMARY KEY,
    name          TEXT NOT NULL,
    phone         TEXT NOT NULL,
    address       TEXT NOT NULL,
    -- Language the greeting uses. After that the agent follows the caller.
    default_lang  TEXT NOT NULL DEFAULT 'hinglish'
                  CHECK (default_lang IN ('en', 'hi', 'hinglish')),
    timezone      TEXT NOT NULL DEFAULT 'Asia/Kolkata',
    slot_minutes  INT  NOT NULL DEFAULT 15 CHECK (slot_minutes > 0),
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE doctors (
    id         SERIAL PRIMARY KEY,
    clinic_id  INT  NOT NULL REFERENCES clinics(id) ON DELETE CASCADE,
    name       TEXT NOT NULL,
    specialty  TEXT NOT NULL,
    fee_inr    INT  NOT NULL CHECK (fee_inr >= 0),
    active     BOOLEAN NOT NULL DEFAULT true
);

-- Weekly working hours. Free slots = these hours minus confirmed bookings,
-- computed in Python, so there is no slots table to keep in sync.
CREATE TABLE doctor_schedule (
    id          SERIAL PRIMARY KEY,
    doctor_id   INT  NOT NULL REFERENCES doctors(id) ON DELETE CASCADE,
    weekday     SMALLINT NOT NULL CHECK (weekday BETWEEN 0 AND 6),  -- 0 = Monday, like date.weekday()
    start_time  TIME NOT NULL,
    end_time    TIME NOT NULL,
    CHECK (start_time < end_time)
);

-- Facts the LLM is allowed to answer from. The LLM writes the reply in the
-- caller's language; the facts themselves are stored once, in English.
CREATE TABLE clinic_faq (
    id         SERIAL PRIMARY KEY,
    clinic_id  INT  NOT NULL REFERENCES clinics(id) ON DELETE CASCADE,
    topic      TEXT NOT NULL,
    fact       TEXT NOT NULL,
    UNIQUE (clinic_id, topic)
);

CREATE TABLE bookings (
    id             SERIAL PRIMARY KEY,
    clinic_id      INT  NOT NULL REFERENCES clinics(id) ON DELETE CASCADE,
    doctor_id      INT  NOT NULL REFERENCES doctors(id),
    patient_name   TEXT NOT NULL,
    patient_phone  TEXT NOT NULL,
    slot_start     TIMESTAMPTZ NOT NULL,
    status         TEXT NOT NULL DEFAULT 'confirmed'
                   CHECK (status IN ('confirmed', 'cancelled')),
    call_id        TEXT,  -- the LangGraph thread that made the booking
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- No double booking: one confirmed booking per doctor per slot. Partial index, so a
-- cancelled booking frees the slot for someone else. If two callers confirm the same
-- slot at once, the second INSERT fails here and the agent offers other slots.
CREATE UNIQUE INDEX bookings_one_per_slot
    ON bookings (doctor_id, slot_start)
    WHERE status = 'confirmed';

-- Reschedule / cancel look bookings up by the caller's phone number.
CREATE INDEX bookings_by_phone
    ON bookings (patient_phone)
    WHERE status = 'confirmed';
