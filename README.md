# clinic-agent

A bilingual (Hindi / English / Hinglish) AI phone receptionist for clinics, built on
[LangGraph](https://langchain-ai.github.io/langgraph/). It answers questions, books,
reschedules and cancels appointments, sends emergencies to 108 / 112 straight away,
and hands off to the front desk when it should.

## Roadmap

| Phase | What gets built | Status |
|---|---|---|
| 1 | Project setup, database, text-only graph: greet → router (LLM) → FAQ / emergency / handoff, terminal chat | done |
| 2 | Booking, reschedule and cancel, confirm step with `interrupt()`, Postgres checkpointer | done |
| 3 | Hinglish test set, latency measurement (pgvector FAQ search: later, see below) | done |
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
uv run pytest -m live -v -s
```

`-s` also prints how long each Groq call took.

## Talk to the receptionist

Put your Groq key in `.env` as `GROQ_API_KEY` (get one at console.groq.com), then:

```bash
uv run clinic-agent chat --state --phone +919800000001
```

- `--phone` pretends to be the caller ID, so the agent can find your bookings.
- `--state` prints how long the turn took and the booking form after each reply.
- The call's state is saved in Postgres after every turn.

Try: "kal shaam 5 baje Dr. Sharma se appointment chahiye, naam Ravi", then "haan".

## How the agent works

Every caller turn runs the LangGraph graph once. Everything the caller hears is
written by the LLM; code only fetches facts and picks the next node.

```
START ─► entry ─┬─ no messages yet ─────► greet ─────────────────────────► END
                ├─ emergency keywords ──► emergency ─────────────────────► END
                └─ otherwise ──► router ─┬─► faq / handoff / clarify /
                                         │   emergency / goodbye ───────► END
                                         └─► booking nodes (below)
```

Booking, rescheduling and cancelling (each step can take several caller turns):

```
router ─► find_booking ─► collect ─► offer_slots ─► ask_confirm ─► confirm ──┐
          reschedule or   asks for   free slots     reads back     waits for  │
          cancel only     what's     from the DB    the details    "haan"     │
                          missing                                             │
finish_booking ◄── router ◄───────────────────────────────────────────────────┘
(saves it)
```

| Node | What it does |
|---|---|
| `greet` | Greets with the clinic's name in its default language |
| `router` | **Structured output:** intent, language, and booking details (doctor, date, time, name, yes/no) |
| `faq` | Answers only from Postgres facts: doctors, fees, hours, address |
| `emergency` | Tells the caller to call 108 / 112 now; ends the call |
| `handoff` | Connects to the front desk when the caller asks for a person |
| `clarify` | Asks again; after 2 misses in a row, hands off |
| `goodbye` | Says bye; ends the call |
| `find_booking` | Reschedule / cancel: finds the caller's booking by phone number |
| `collect` | Asks for what's missing: doctor, patient's name, phone, date |
| `offer_slots` | Offers up to 3 free times (or the next free day) |
| `ask_confirm` | Reads the details back and asks "confirm karun?" |
| `confirm` | `interrupt()`: pauses the graph until the caller answers |
| `finish_booking` | Saves the booking, moves it or cancels it, then says so |

Every node except `router`, `confirm` and `find_booking` (when it finds the booking)
speaks, and the LLM writes every word. Plain Python only fetches data and picks the
next node: the booking rules are in `booking.py`.

- **Emergency keywords** (`safety.py`) send the call straight to `emergency`,
  without waiting for the router. They never speak; the LLM still writes the reply.
- **If the LLM is down**, the agent says one fixed fallback line and transfers the
  call (`prompts.py`), so the caller never hears silence.
- **State** (`CallState` in `graph.py`) is the call's memory, saved after every turn
  under the call's id. **Context** holds the LLM, database and clinic, passed to every
  node and never saved.

## Layout

```
db/
  001_schema.sql       tables: clinics, doctors, doctor_schedule, clinic_faq, bookings
  002_seed.sql         made-up sample clinic
src/clinic_agent/
  config.py            settings from env / .env
  db.py                async Postgres queries (connection pool)
  llm.py               RouteDecision + Groq client
  booking.py           booking rules in plain Python: free slots, what to ask next
  prompts.py           instructions for every node
  safety.py            emergency keyword check
  graph.py             the agent, top to bottom: state, context, nodes, wiring
  call.py              one phone call = one thread
  cli.py               terminal chat
tests/
  stub_llm.py          scripted fake LLM, used by the graph tests
  test_booking.py      booking / reschedule / cancel against the real database
  test_live_groq.py    the Hinglish test set, against real Groq
```

## Database notes

- **No slots table.** Free slots are a doctor's weekly hours (`doctor_schedule`) minus
  confirmed bookings, worked out in Python.
- **No double booking.** A partial unique index allows one *confirmed* booking per
  doctor per slot. Cancelling frees the slot. If two callers confirm the same slot at
  the same moment, the database rejects the second one.
- **Times are worked out by the LLM, checked by Python.** The router turns "parso
  shaam 5 baje" into `2026-12-18` and `17:00` (it is told today's date). Python then
  refuses past dates and dates more than 30 days ahead.
- **FAQ facts, not scripts.** `clinic_faq` stores facts in English. The LLM writes the
  answer in the caller's language from these facts, so it can't make up fees or hours.

## Why no pgvector search yet

The plan had FAQ answers found by vector search (pgvector). With one clinic and a
handful of facts, giving the LLM all of them is simpler and more accurate. Vector
search is worth adding when a clinic has dozens of pages of information; pgvector is
already installed in the database for that day.
