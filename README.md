# clinic-agent

A bilingual (Hindi / English / Hinglish) AI phone receptionist for clinics, built on
[LangGraph](https://langchain-ai.github.io/langgraph/). It answers questions, books,
reschedules and cancels appointments, sends emergencies to 108 / 112 straight away,
and hands off to the front desk when it should.

## Roadmap

| Phase | What gets built | Status |
|---|---|---|
| 1 | Project setup, database, text-only graph: greet → router (LLM) → FAQ / emergency / handoff, terminal chat | done |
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

Tests marked `db` are skipped if Postgres isn't running. Tests marked `live` call the
real Groq API and are skipped unless `GROQ_API_KEY` is set:

```bash
uv run pytest -m live -v
```

## Talk to the receptionist

Put your Groq key in `.env` as `GROQ_API_KEY` (get one at console.groq.com), then:

```bash
uv run clinic-agent chat --state
```

`--state` prints the router's decision (intent, language) after each reply.

## How the agent works

Every caller turn runs the LangGraph graph once. Everything the caller hears is
written by the LLM; code only fetches facts and picks the next node.

```
START ─► entry ─┬─ no messages yet ──────► greet ──────────────────────► END
                ├─ emergency keywords ───► emergency ──────────────────► END
                └─ otherwise ───► router ─┬─► faq ──────────────────────► END
                                          ├─► emergency ────────────────► END
                                          ├─► handoff ──────────────────► END
                                          └─► clarify ──────────────────► END
```

| Node | LLM | What it does |
|---|---|---|
| `greet` | reply | Greets with the clinic's name in its default language |
| `router` | structured output | Decides intent and the caller's language |
| `faq` | reply | Answers only from Postgres facts: doctors, fees, hours, address |
| `emergency` | reply | Tells the caller to call 108 / 112 now; ends the call |
| `handoff` | reply | Connects to the front desk (booking requests too, until Phase 2) |
| `clarify` | reply | Asks again; after 2 misses in a row, hands off |

- **Emergency keywords** (`graph/safety.py`) send the call straight to `emergency`,
  without waiting for the router. They never speak; the LLM still writes the reply.
- **If the LLM is down**, the agent says one fixed fallback line and transfers the
  call (`graph/prompts.py`), so the caller never hears silence.
- **State** (`graph/state.py`) is the call's memory, saved after every turn under the
  call's id. **Context** (`graph/context.py`) holds the LLM, database and clinic,
  passed to every node and never saved.

## Layout

```
db/
  001_schema.sql       tables: clinics, doctors, doctor_schedule, clinic_faq, bookings
  002_seed.sql         made-up sample clinic
src/clinic_agent/
  config.py            settings from env / .env
  db.py                async Postgres queries (connection pool)
  llm/
    base.py            LLM interface + RouteDecision
    groq.py            Groq client
    stub.py            scripted LLM for tests
  graph/
    state.py           CallState
    context.py         Context: llm, db, clinic
    prompts.py         instructions for every node
    safety.py          emergency keyword check
    nodes.py           nodes + routing functions
    builder.py         wires the graph, adds the checkpointer
  call.py              one phone call = one thread
  cli.py               terminal chat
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
