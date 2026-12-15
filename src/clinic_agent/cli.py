"""Talk to the receptionist in the terminal: `uv run clinic-agent chat`."""

import argparse
import asyncio
import sys
import uuid

from clinic_agent.call import Call
from clinic_agent.config import get_settings
from clinic_agent.db import Database
from clinic_agent.graph.builder import build_graph
from clinic_agent.graph.context import Context
from clinic_agent.llm.groq import GroqLLM


async def chat(show_state: bool) -> int:
    settings = get_settings()
    key = settings.groq_api_key.get_secret_value() if settings.groq_api_key else ""
    if not key:
        print("GROQ_API_KEY is not set. Add it to .env (see .env.example).", file=sys.stderr)
        return 1

    async with Database(settings.database_url) as db:
        clinic = await db.get_clinic(settings.clinic_id)
        if clinic is None:
            print(f"No clinic with id {settings.clinic_id} in the database.", file=sys.stderr)
            return 1

        llm = GroqLLM(key, settings.groq_model, settings.llm_timeout_s)
        call = Call(build_graph(), Context(llm=llm, db=db, clinic=clinic), f"cli-{uuid.uuid4()}")

        print(f"Calling {clinic.name}. Type your message; Ctrl+D or 'bye' hangs up.\n")
        print(f"agent> {await call.start()}")
        while not call.ended:
            try:
                text = (await asyncio.to_thread(input, "you>   ")).strip()
            except EOFError:
                break
            if text.lower() in {"bye", "quit", "exit"}:
                break
            if not text:
                continue
            print(f"agent> {await call.say(text)}")
            if show_state and call.state:
                s = call.state
                print(f"        [intent={s['intent']} lang={s['lang']} misses={s['misses']}]")
        print("\n(call ended)")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="clinic-agent")
    sub = parser.add_subparsers(dest="command", required=True)
    chat_cmd = sub.add_parser("chat", help="talk to the receptionist in the terminal")
    chat_cmd.add_argument("--state", action="store_true", help="show intent and language")
    args = parser.parse_args()
    if args.command == "chat":
        sys.exit(asyncio.run(chat(args.state)))
