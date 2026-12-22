"""Talk to the receptionist in the terminal: `uv run clinic-agent chat`."""

import argparse
import asyncio
import sys
import uuid
from pathlib import Path

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from clinic_agent import rag
from clinic_agent.call import Call
from clinic_agent.config import Settings, get_settings
from clinic_agent.db import Database
from clinic_agent.graph import Context, build_graph
from clinic_agent.llm import GroqLLM

RAG_SCHEMA = "db/003_rag.sql"


def make_retriever(settings: Settings, db: Database) -> rag.Retriever:
    return rag.Retriever(
        db,
        rag.Embedder(settings.embed_model),
        rag.Reranker(settings.rerank_model) if settings.rag_rerank else None,
        use_vector=settings.rag_vector,
        use_fts=settings.rag_fts,
        candidates=settings.rag_candidates,
        top_k=settings.rag_top_k,
        min_score=settings.rag_min_score,
        query_mode=settings.rag_query,
    )


async def ingest(folder: str) -> int:
    """Load data/docs into doc_chunks. Safe to rerun: unchanged sections are skipped."""
    settings = get_settings()
    sections = rag.read_docs(folder)
    print(f"Read {len(sections)} sections from {folder}. Embedding with {settings.embed_model}...")
    async with Database(settings.database_url) as db:
        await db.run_script(await asyncio.to_thread(Path(RAG_SCHEMA).read_text))
        stats = await rag.ingest(
            db, rag.Embedder(settings.embed_model), settings.clinic_id, sections
        )
    print(", ".join(f"{k}: {v}" for k, v in stats.items()))
    return 0


async def chat(phone: str | None, show_state: bool) -> int:
    settings = get_settings()
    key = settings.groq_api_key.get_secret_value() if settings.groq_api_key else ""
    if not key:
        print("GROQ_API_KEY is not set. Add it to .env (see .env.example).", file=sys.stderr)
        return 1

    # The call's state is saved in Postgres after every turn (tables made by setup()).
    async with (
        Database(settings.database_url) as db,
        AsyncPostgresSaver.from_conn_string(settings.database_url) as checkpointer,
    ):
        await checkpointer.setup()
        clinic = await db.get_clinic(settings.clinic_id)
        if clinic is None:
            print(f"No clinic with id {settings.clinic_id} in the database.", file=sys.stderr)
            return 1

        llm = GroqLLM(
            key, settings.groq_model, settings.llm_timeout_s, settings.groq_reasoning_effort
        )
        retriever = None
        if settings.rag_enabled:
            print("Loading the document search models...")
            retriever = make_retriever(settings, db)
            await retriever.warm_up()
        classifier = None
        if settings.router == "lora":
            from clinic_agent.intent_model import IntentClassifier

            print("Loading the intent classifier...")
            classifier = IntentClassifier(settings.intent_adapter)
        context = Context(
            llm=llm,
            db=db,
            clinic=clinic,
            retriever=retriever,
            intent_model=classifier,
            intent_threshold=settings.intent_threshold,
        )
        call = Call(build_graph(checkpointer), context, f"cli-{uuid.uuid4()}", phone)

        print(f"Calling {clinic.name}. Type your message; Ctrl+D or 'quit' hangs up.\n")
        print(f"agent> {await call.start()}")
        while not call.ended:
            try:
                text = (await asyncio.to_thread(input, "you>   ")).strip()
            except EOFError:
                break
            if text.lower() in {"quit", "exit"}:
                break
            if not text:
                continue
            print(f"agent> {await call.say(text)}")
            if call.state and call.state["intent"] == "faq" and call.state["sources"]:
                print(f"        (sources: {', '.join(call.state['sources'])})")
            if show_state and call.state:
                s = call.state
                print(
                    f"        [{call.last_turn_ms} ms | intent={s['intent']} lang={s['lang']} "
                    f"flow={s['flow']} doctor={s['doctor_name']} date={s['date']} "
                    f"time={s['time']} chosen={s['chosen']}]"
                )
        print("\n(call ended)")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="clinic-agent")
    sub = parser.add_subparsers(dest="command", required=True)
    chat_cmd = sub.add_parser("chat", help="talk to the receptionist in the terminal")
    chat_cmd.add_argument("--phone", help="pretend caller ID, e.g. +919800000001")
    chat_cmd.add_argument("--state", action="store_true", help="show timing and the booking form")
    ingest_cmd = sub.add_parser("ingest", help="load the clinic documents for search")
    ingest_cmd.add_argument("--docs", default=None, help="folder of .md files (default: DOCS_DIR)")
    args = parser.parse_args()
    if args.command == "chat":
        sys.exit(asyncio.run(chat(args.phone, args.state)))
    if args.command == "ingest":
        sys.exit(asyncio.run(ingest(args.docs or get_settings().docs_dir)))
