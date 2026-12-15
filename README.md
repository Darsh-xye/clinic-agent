# clinic-agent

A bilingual (Hindi / English / Hinglish) AI phone receptionist for clinics, built on
[LangGraph](https://langchain-ai.github.io/langgraph/). It answers questions, books,
reschedules and cancels appointments, sends emergencies to 108 / 112 straight away,
and hands off to the front desk when it should.

## Roadmap

| Phase | What gets built | Status |
|---|---|---|
| 1 | Project setup, database, text-only graph: greet → router (LLM) → FAQ / emergency / handoff, terminal chat | in progress |
| 2 | Booking, reschedule and cancel, confirm step with `interrupt()`, Postgres checkpointer | |
| 3 | FAQ search with pgvector, Hinglish test set, latency measurement | |
| 4 | Voice loop: FastAPI WebSocket, streaming speech-to-text and text-to-speech, barge-in | |
| 5 | Phone line, SMS, Redis live call state, staff dashboard, deployment | |

## Getting started

You need [uv](https://docs.astral.sh/uv/) and Docker.

```bash
cp .env.example .env
```

```bash
docker compose up -d
```

```bash
uv sync
```

```bash
uv run pytest
```

`docker compose up` starts Postgres with pgvector and, the first time only, runs the
files in `db/` in name order: the schema, then sample data for one clinic and three
doctors. To start again from a clean database:

```bash
docker compose down -v && docker compose up -d
```

Tests marked `db` are skipped if Postgres isn't running.

## Layout

```
db/
  001_schema.sql       tables: clinics, doctors, doctor_schedule, clinic_faq, bookings
  002_seed.sql         made-up sample clinic
src/clinic_agent/
  config.py            settings from env / .env
  db.py                async Postgres queries (connection pool)
tests/
```

## Database notes

- **No slots table.** Free slots are a doctor's weekly hours (`doctor_schedule`) minus
  confirmed bookings, worked out in Python.
- **No double booking.** A partial unique index allows one *confirmed* booking per
  doctor per slot. Cancelling frees the slot. If two callers confirm the same slot at
  the same moment, the database rejects the second one.
- **FAQ facts, not scripts.** `clinic_faq` stores facts in English. The LLM writes the
  answer in the caller's language from these facts, so it can't make up fees or hours.
