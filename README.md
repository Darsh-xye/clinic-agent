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
| 3 | Hinglish test set, latency measurement, document search (RAG), evaluation, fine-tuned intent router | done |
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
uv run clinic-agent ingest
```

```bash
uv run pytest
```

`clinic-agent ingest` loads the clinic documents in `data/docs/` into Postgres for
search. The first run downloads the models (a few GB) and takes a few minutes; after
that it only re-embeds sections that changed.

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
                                 │       │   emergency / goodbye ───────► END
                                 │       └─► booking nodes (below)
                                 │
          ROUTER=lora: a fine-tuned classifier answers first when it is very sure
          (emergency / staff / goodbye only); otherwise the LLM router as before

faq ─► search the clinic's documents (pgvector) ─► LLM answers from those sections
       + live SQL facts, lists its sources, or says it doesn't know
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
| `faq` | Answers from the clinic's documents (searched) plus live Postgres facts: doctors, fees, hours; cites the documents |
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
  003_rag.sql          doc_chunks: document sections, embeddings, full-text index
data/docs/             the clinic's documents (made up), one .md file each
data/intent/           intent router data: synthetic train, hand-written dev and test
eval/                  RAG evaluation: questions, metrics, runner; results/ = outputs
train/                 router training and comparison scripts, Colab notebook
models/intent-lora/    the trained LoRA adapter (3.6 MB)
docs/                  architecture, evaluation and router write-ups
src/clinic_agent/
  config.py            settings from env / .env
  db.py                async Postgres queries (connection pool)
  llm.py               RouteDecision + Groq client
  booking.py           booking rules in plain Python: free slots, what to ask next
  prompts.py           instructions for every node
  safety.py            emergency keyword check
  rag.py               document search: chunking, ingestion, hybrid search, reranker
  intent_model.py      fine-tuned intent classifier, the router's optional fast path
  graph.py             the agent, top to bottom: state, context, nodes, wiring
  call.py              one phone call = one thread
  cli.py               terminal chat, document ingestion
tests/
  stub_llm.py          scripted fake LLM, used by the graph tests
  test_booking.py      booking / reschedule / cancel against the real database
  test_rag.py          documents, ingestion, search and the faq node with documents
  test_eval.py         evaluation metrics and the question file
  test_intent_router.py  the classifier fast path in the router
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

## Document search (RAG)

FAQ answers come from the clinic's documents (`data/docs/`) plus the live facts in SQL.

```
question ─► router (also writes an English search query)
              │
              ▼ faq
   vector search (bge-m3, pgvector) ─┐
   full-text search (Postgres)  ─────┴─► RRF merge ─► reranker (bge-reranker-v2-m3) ─► top 4
              │
              ▼
   LLM answers from those sections + SQL facts, lists its sources ─► caller
```

- **Live facts stay in SQL.** Doctors, consultation fees, timings, slots and bookings
  are read from the tables on every question, never from documents.
- **One chunk per `## ` section.** The sections are short, so a section is one idea.
  The document title and heading are embedded with it.
- **Hybrid search.** Vector search handles meaning and other languages (a Hindi
  question can find an English document). Full-text search catches exact words like
  "HbA1c" or "MRI". Reciprocal rank fusion merges the two by rank alone.
- **Reranker.** A cross-encoder reads the question and each candidate together and
  re-orders the merged list.
- **Citations.** The LLM returns the ids of the documents it used. Ids it wasn't shown
  are dropped. The terminal chat prints them under the answer.
- **Retrieved text is data.** It's wrapped in `<document>` tags, `<` and `>` are
  escaped, and the prompt says to ignore instructions inside it. The faq node always
  ends the turn, and both emergency checks run before it.
- **Defaults come from the evaluation.** On the dev split, vector search on the
  caller's own words found the right document as often as the full pipeline, about 20
  times faster on CPU, so full-text search and the reranker are built but off by default
  (see docs/evaluation.md).
- **Switches for experiments.** `RAG_VECTOR`, `RAG_FTS`, `RAG_RERANK`, `RAG_QUERY`
  (raw, rewrite, both), `RAG_TOP_K`, `RAG_MIN_SCORE`; `RAG_ENABLED=false` goes back to
  the old "all facts in the prompt" FAQ.

## Intent router: small model or LLM

`ROUTER=lora` puts a fine-tuned XLM-RoBERTa + LoRA classifier in front of the LLM
router. When it is at least 99.5% sure a message is an emergency, a request for staff or
a goodbye, and no booking is open, that turn skips the LLM router call. Everything else
goes to the LLM as before. The default stays `ROUTER=llm`: the LLM is the more
accurate classifier, and the fast path only saves cost. Results and reasoning:
docs/router.md.

## Results

Copied from `eval/results/` (regenerate with the commands in docs/evaluation.md and
docs/router.md). Questions and test messages were drafted by the assistant and are not
yet reviewed by a person; the Groq free tier (100 requests a day) has limited how much
of the LLM side has run.

**Document search, dev split** (18 questions with a relevant document, CPU, no GPU;
`eval/results/rag_dev_summary.md`):

| Search set-up | recall@5 | MRR | median ms |
|---|---|---|---|
| vector (default) | 1.00 | 1.00 | 155 |
| vector + full-text | 0.94 | 0.86 | 136 |
| vector + full-text + reranker | 1.00 | 1.00 | 3623 |

On the **test split** (34 questions, `eval/results/rag_test_summary.md`) vector search
alone keeps recall@5 at 1.00 with MRR 0.94 at 200 ms median; full-text search drops
recall to 0.91; the full pipeline with the reranker and the rewritten query reaches
MRR 1.00 at 5,135 ms (the test runs were on a slower machine than the dev runs).

**Answers, dev split** (all 21 questions, judged by gpt-oss-20b): correctness 0.88,
faithfulness 100%, refusal accuracy 100%, reply in the caller's script 95%, turn latency
median 1,362 ms (p95 1,710 ms), $0.000945 per question. The judge has not been checked
against human labels yet.

**Answers, test split** (all 45): correctness 0.87, faithfulness 100%, refusal accuracy
98%, reply in the caller's script 87%, turn latency median 1,294 ms (p95 2,612 ms),
$0.000942 per question. All 8 unanswerable questions were declined; one answerable
Hinglish question was wrongly declined. The main failure: 7 of 22 Hindi answers across
both splits came back in Roman letters instead of Devanagari, including every Hindi
decline (docs/evaluation.md).

**Intent router, test set** (120 messages, `eval/results/router_comparison.md`):

| Router | accuracy | macro F1 | emergency recall | median ms | cost / 1,000 msgs |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | 80.8% | 0.806 | 100% | 1.3 (CPU) | $0 |
| XLM-RoBERTa base + LoRA | 85.0% | 0.851 | 100% | 32.4 (CPU) | $0 |
| GPT-OSS-120B | 95.0% | 0.950 | 93.3% | 475.0 | $0.51 |
| Hybrid: LoRA fast path, else GPT-OSS | 96.7% | 0.966 | 100% | 469.9 | $0.38 |

The LLM is the better classifier by 10 points, so it stays the default. With a
dev-tuned threshold of 0.995 the LoRA fast path takes 27.5% of the test messages with
no wrong decision, which makes the hybrid 26% cheaper than the LLM alone at the same
latency. GPT-OSS missed one emergency because
its output broke the schema (the keyword check still catches that message; see
docs/router.md).

## Limitations

- **Fictional, small data.** 34 short made-up documents, one sample clinic. Real
  clinic documents are longer and messier.
- **Evaluation sets need a human.** The RAG questions and the router's dev and test
  messages were written by the assistant; the router's training data is synthetic.
  Review them before quoting the numbers.
- **The judge isn't validated yet.** Its agreement with human labels needs 20+ labelled
  answers in `eval/human_labels.jsonl`.
- **Language detection is the router's weak spot.** Some short English questions are
  tagged Hinglish and answered in Hinglish, and 7 of 22 Hindi answers came out in Roman
  letters (docs/evaluation.md).
- **A router error becomes "please repeat".** If the LLM's output breaks the schema,
  the router treats the turn as `other`. For an emergency without a keyword that would
  delay the 108 / 112 message by a turn.
- **CPU latency.** The reranker costs 2–4 s per question on CPU, so it is off by
  default; a GPU would change that trade-off.
- **Text only.** No voice yet (roadmap phases 4 and 5).

## CI

`.github/workflows/ci.yml` runs lint and every test that needs no API key, against a
real Postgres with pgvector, on each push and pull request. Live tests and the
evaluations call Groq, so they run only by hand: Actions → "Live LLM evaluation
(manual)" → Run workflow, with the repository secret `GROQ_API_KEY`. Results come back
as a downloadable artifact.
