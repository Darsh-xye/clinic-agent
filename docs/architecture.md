# Architecture (as of Phase 0)

What the agent is today, before the RAG, evaluation and router work. Everything here
was read from the code on `main` (commit `6146b8c`); nothing was changed to write it.

## The big picture

A caller's message goes through one run of a LangGraph graph. The graph decides what
the caller wants, does any database work in plain Python, and asks the LLM to write
the reply. Every sentence the caller hears is written by the LLM; the only fixed text
is two fallback lines used when the LLM is down (`prompts.FALLBACK_HANDOFF`,
`prompts.FALLBACK_EMERGENCY`).

```
caller text ─► Call.say() ─► graph run ─► reply text
                               │
                 ┌─────────────┼──────────────┐
             Groq LLM      Postgres        Checkpointer
          (route + reply) (clinic data,   (call state between
                           bookings)       turns, by call_id)
```

| File | Job |
|---|---|
| `src/clinic_agent/graph.py` | State, context, routing functions, the 13 nodes, wiring |
| `src/clinic_agent/llm.py` | `GroqLLM.route()` (structured `RouteDecision`) and `.reply()` (text) |
| `src/clinic_agent/prompts.py` | Every system prompt, plus the two fallback lines |
| `src/clinic_agent/booking.py` | Booking rules in plain Python: details, next step, free slots |
| `src/clinic_agent/safety.py` | Emergency keyword regex (English, Hinglish, Devanagari) |
| `src/clinic_agent/db.py` | Async Postgres queries (psycopg 3 pool) |
| `src/clinic_agent/call.py` | One call = one LangGraph thread; `start()` and `say()` |
| `src/clinic_agent/cli.py` | `clinic-agent chat`: terminal chat with a Postgres checkpointer |
| `src/clinic_agent/config.py` | Settings from env / `.env` |

Versions: langgraph 1.3.3, langchain-groq 1.2.1, Postgres 16 with pgvector (Docker
image `pgvector/pgvector:pg16`). Default model: `openai/gpt-oss-120b` on Groq with
`reasoning_effort=low`.

## Graph: the 13 nodes

```
START ─► entry() ─┬─ no messages yet ───────► greet ─────────────────────► END
                  ├─ emergency keywords ────► emergency ─────────────────► END
                  └─ otherwise ──► router ─► after_router() ─┬─► faq ────► END
                                                             ├─► emergency ► END
                                                             ├─► handoff ──► END
                                                             ├─► clarify ──► END
                                                             ├─► goodbye ──► END
                                                             └─► booking.next_step()

booking.next_step() ─► find_booking ─► collect ─► offer_slots ─► ask_confirm ─► confirm
                                                                                  │
                         confirm resumes on the next caller message ─► entry() ──┘
                         (emergency check again, then router reads yes / no)
router ─► finish_booking ─► END   (or back to offer_slots if the slot was just taken)
```

| # | Node | LLM calls | What it does | Next |
|---|---|---|---|---|
| 1 | `greet` | reply | First turn of the call: greets with the clinic's name | END |
| 2 | `router` | route | Fills `RouteDecision`: intent, language, booking details. Router failure → intent `other` | `after_router()` |
| 3 | `faq` | reply | Answers clinic questions from facts pasted into the prompt (see below) | END |
| 4 | `emergency` | reply | Tells the caller to call 108 / 112; ends the call. Fallback line if the LLM fails | END |
| 5 | `handoff` | reply | Transfers to staff (asked for staff, or too many misunderstandings); ends the call | END |
| 6 | `clarify` | reply | Asks the caller to repeat; `misses += 1` | END |
| 7 | `goodbye` | reply | Thanks the caller; ends the call | END |
| 8 | `find_booking` | reply if not found | Reschedule / cancel: finds the caller's booking by phone number | booking step or END |
| 9 | `collect` | reply | Asks for the missing booking details (doctor, name, phone, date) | END |
| 10 | `offer_slots` | reply | Computes free slots, offers up to 3; skips speaking if the exact time asked is free | `ask_confirm` or END |
| 11 | `ask_confirm` | reply | Reads the details back and asks to confirm | `confirm` |
| 12 | `confirm` | none | `interrupt()`: pauses the graph until the caller answers | `entry()` |
| 13 | `finish_booking` | reply | Saves the booking, move or cancellation | END or `offer_slots` |

Routing functions (`entry`, `after_router`, `after_find_booking`, `after_offer_slots`,
`after_finish_booking`, `booking.next_step`) are plain Python. No LLM decides an edge
except through the intent the router writes into state.

**Order of safety checks.** `entry()` runs `safety.sounds_like_emergency()` on every
caller message before the router, including the message that resumes `confirm`. A
keyword hit goes straight to `emergency` without calling the router. The router can
also return `emergency` for wording the regex misses. Any RAG step added later must
sit after both checks, inside the `faq` path.

**Typical LLM calls per caller turn:** 2 (one route, one reply). `greet` is 1. The
turn that asks for confirmation ends paused inside `confirm`; the caller's answer
resumes it there and goes `entry` → `router` → `finish_booking` (2 calls).

## State: `CallState`

Saved by the checkpointer after every turn, keyed by `thread_id = call_id`.

| Field | Type | Meaning |
|---|---|---|
| `messages` | `list[AnyMessage]` (`add_messages` reducer: appends) | The conversation |
| `call_id` | `str` | Also the checkpointer thread id |
| `caller_phone` | `str \| None` | Caller ID, or the number the caller said |
| `lang` | `"en" \| "hi" \| "hinglish"` | Language to reply in; follows the caller each turn |
| `intent` | `Intent \| None` | Router's decision for the latest turn |
| `misses` | `int` | "Didn't understand" turns in a row; at `MAX_MISSES = 2` → handoff |
| `call_ended` | `bool` | Set by emergency, handoff, goodbye, or a fallback line |
| `flow` | `"book" \| "reschedule" \| "cancel" \| None` | Booking form in progress |
| `patient_name`, `doctor_id`, `doctor_name`, `date`, `time`, `part_of_day` | | Booking details gathered so far |
| `offered`, `chosen` | `list[str]`, `str \| None` | Slots offered / slot to confirm (ISO datetimes) |
| `booking_id`, `old_booking` | | Existing booking for reschedule / cancel |
| `awaiting_confirm`, `confirmed` | `bool`, `bool \| None` | Confirmation question asked / the answer |
| `note` | `str \| None` | Something the next reply must mention ("that slot was just taken") |

The booking fields and their empty values are defined once in `booking.EMPTY_BOOKING`.

`Context` (not saved, rebuilt per call): `llm`, `db`, `clinic`. Nodes read it through
`Runtime[Context]`.

## Intent labels

From `llm.Intent`, filled by the router through `RouteDecision.intent`:

| Label | Meaning (from the field description) | Goes to |
|---|---|---|
| `faq` | Question about the clinic: timings, fees, doctors, address, payment, parking | `faq` |
| `book` | New appointment, including answering booking questions | booking nodes |
| `reschedule` | Move an appointment | booking nodes |
| `cancel` | Cancel an appointment | booking nodes |
| `emergency` | Medical emergency happening now | `emergency` |
| `staff` | Wants to talk to a person | `handoff` |
| `goodbye` | Wants to end the call | `goodbye` |
| `other` | Unclear, unrelated or empty | `clarify`, or booking nodes if a form is open, or `handoff` after 2 misses |

Eight labels. The Phase 3 router must produce exactly these. Note that `RouteDecision`
also extracts booking details (name, doctor, date, time, phone, confirms) and the
language in the same call. A classifier that only predicts intent cannot replace that
call on booking turns (see "Open points").

## Database

Schema in `db/001_schema.sql`, seed in `db/002_seed.sql` (loaded by Docker on first
start and by CI with `psql`). The `vector` extension is already enabled; no table uses
it yet.

| Table | Columns that matter | Used by |
|---|---|---|
| `clinics` | name, phone, address, `default_lang`, timezone, `slot_minutes` | `get_clinic` at call start |
| `doctors` | clinic_id, name, specialty, `fee_inr`, active | router prompt, `faq`, booking |
| `doctor_schedule` | doctor_id, weekday (0 = Monday), start_time, end_time | `faq` (hours), free slots |
| `clinic_faq` | clinic_id, topic, fact; unique (clinic_id, topic) | `faq` |
| `bookings` | doctor_id, patient_name, patient_phone, slot_start, status, call_id | booking nodes |

Integrity rules in the database, not in Python:
- `bookings_one_per_slot`: partial unique index on `(doctor_id, slot_start) WHERE
  status = 'confirmed'`. Two callers confirming the same slot: the second insert fails
  with `UniqueViolation`, `create_booking` returns `None`, and the agent offers other
  times.
- `bookings_by_phone`: partial index for reschedule / cancel lookups.

Seed data (fictional): Shanti Family Clinic, 3 doctors (Dr. Anjali Sharma, General
Physician, ₹500; Dr. Rohan Mehta, Pediatrician, ₹600; Dr. Priya Iyer, Dermatologist,
₹800), their weekly hours, and 4 FAQ facts (hours, address, parking, payment).

Free slots are computed, not stored: weekly hours minus confirmed bookings, 15-minute
slots, at least 30 minutes' notice, up to 30 days ahead, in Asia/Kolkata time.

The LangGraph Postgres checkpointer (`AsyncPostgresSaver`, used by the CLI) creates its
own tables on `setup()`. Tests use `InMemorySaver`, except one test that checks resume
through Postgres.

## The current FAQ path

1. `router` returns `intent = "faq"`.
2. `faq` node loads, on every FAQ turn: all active doctors (`list_doctors`), all their
   weekly hours (`doctor_hours`) and all rows of `clinic_faq` (`list_faq`).
3. `prompts.faq()` pastes all of it into the system prompt with the rule "Answer using
   ONLY the facts below. If the answer isn't there, say you don't have that information
   and offer to connect them to the front desk."
4. `speak()` sends that prompt and the full message history to `GroqLLM.reply()`.

There is no retrieval, no citation, and no measurement of whether answers are correct.
This works because the whole knowledge base is 4 facts plus 3 doctors. It stops working
once there are dozens of documents (prompt size, cost, rate limit, and the model mixing
up facts). Facts are stored once, in English; the LLM answers in the caller's language.

Doctor fees and hours come from SQL (`doctors`, `doctor_schedule`), not from
`clinic_faq`. Those are structured facts the booking flow also uses, so they should stay
in SQL when RAG arrives.

## Test baseline

Run on branch `phase-0/architecture` (same code as `main` 6146b8c), Postgres from
`docker compose up -d`, no `GROQ_API_KEY`:

```bash
uv run pytest -q -rs
```

| Setup | Result |
|---|---|
| Postgres up, no API key | **68 passed, 24 skipped, 0 failed** |
| Postgres down, no API key | 37 passed, 55 skipped, 0 failed (DB tests skip, they don't fail) |

92 tests collected:

| File | Tests | Needs |
|---|---|---|
| `tests/test_safety.py` | 21 | nothing |
| `tests/test_config.py` | 1 | nothing |
| `tests/test_graph.py` | 15 | nothing (stub LLM, fake clinic data); 1 test (`@pytest.mark.db`) needs Postgres |
| `tests/test_db.py` | 14 | Postgres (`pytestmark = db`) |
| `tests/test_booking.py` | 17 | Postgres (`pytestmark = db`) |
| `tests/test_live_groq.py` | 24 | `GROQ_API_KEY` (`pytestmark = live`): real Groq router and greeting calls |

All non-live tests use `tests/stub_llm.py` (`StubLLM`), which returns scripted
`RouteDecision`s and canned replies, so they test the graph's wiring, not the LLM.

**Live tests have no recorded passing baseline.** The last run reported (before PR #3,
on the developer's machine) was 15 passed, 9 failed: 5 language-label failures (Roman
Hinglish tagged `hi`) and 4 Groq 429 rate-limit errors. PR #3 changed the language rule,
set `reasoning_effort=low` and added retries for the live tests, but the live suite has
not been rerun since. It needs to be rerun before its numbers are used anywhere.

CI (`.github/workflows/ci.yml`) already runs ruff and the non-live tests against a
pgvector service on every push to `main` and every pull request. Live tests skip in CI
because there is no key.

## Findings that matter for the next phases

1. **Seed data contradicts itself.** The `hours` fact says "Saturday evening and Sunday
   closed", but `doctor_schedule` has Dr. Mehta on Saturday 16:00–19:00. The FAQ prompt
   gets both. The RAG corpus has to fix this (one source of truth per fact) or an eval
   question about Saturday evening has no correct answer.
2. **The router does more than classify.** One structured call returns intent, language
   and up to 7 booking fields. A fine-tuned intent classifier can only replace the
   intent part. Options are discussed in the Phase 3 plan; the simplest honest one is
   to use the classifier for the routing decision and still call the LLM when a booking
   form is open or the intent is a booking intent.
3. **Emergency is already two layers deep** (regex in `entry()`, then the router). RAG
   goes inside `faq`, after both. Nothing retrieved can change routing.
4. **Groq free tier is 8000 tokens per minute** (seen in the 429 errors). Groq counted
   1,316–1,464 tokens per router request in those errors. A 60-question eval with an LLM answer
   and an LLM judge per question will take several minutes and must retry on 429.
5. **Latency target is about 1,500 ms per caller turn** (router + reply). RAG adds an
   embedding call, two searches and a reranker. These must be measured, not assumed.
6. **No cost or latency numbers are recorded anywhere in the repo yet.** The live tests
   print times but save nothing. Phase 2 starts from zero.
7. **`clinic_faq` is English only and keyed by topic.** Multilingual retrieval means a
   Hindi or Hinglish question must find an English document (cross-lingual search),
   or the corpus has to hold documents in several languages.
