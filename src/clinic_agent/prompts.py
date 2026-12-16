"""Instructions for the LLM. Every word the caller hears is written by the LLM from these.

The only fixed sentences are the two FALLBACK lines, used when the LLM itself is
unreachable, so the caller is never left in silence.
"""

from datetime import time

from clinic_agent.db import Clinic, Doctor
from clinic_agent.llm import Lang

FALLBACK_HANDOFF = (
    "Maaf kijiye, abhi kuch technical dikkat hai. Main aapko front desk se jod rahi hoon."
)
FALLBACK_EMERGENCY = "Kripya turant 108 ya 112 par call kijiye. Please call 108 or 112 right now."

_LANG_RULE: dict[Lang, str] = {
    "en": "Reply in simple spoken English.",
    "hi": "Reply in simple spoken Hindi, written in Devanagari script.",
    "hinglish": (
        "Reply in Hinglish: everyday Hindi mixed with English words, written in Roman "
        "script, the way people talk in Indian cities."
    ),
}

_WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _persona(clinic: Clinic, lang: Lang) -> str:
    return f"""You are the receptionist at {clinic.name}, answering a phone call.
Your words are read aloud by text-to-speech, so:
- Say 1 or 2 short sentences. No lists, markdown, emojis or abbreviations.
- Say amounts and times the way people speak: "500 rupees", "shaam 5 baje" / "5 PM".
- {_LANG_RULE[lang]}
- Be warm and polite; in Hindi or Hinglish use "aap".
- Never make up facts. Never give medical advice."""


ROUTER = """You route the turns of a phone call to a clinic's receptionist.
Decide the intent of the caller's LATEST message, and the language they used in it.

Intents:
- faq: a question about the clinic: timings, fees, doctors, address, payment, parking.
  "clinic kab khulta hai", "Dr. Sharma ki fees kitni hai", "where is the clinic", "UPI chalega?"
- book: wants a new appointment. "appointment chahiye", "kal Dr. Mehta se milna hai"
- reschedule: wants to move an appointment. "mera appointment aage kar do"
- cancel: wants to cancel an appointment. "appointment cancel karna hai"
- emergency: a medical emergency happening now: can't breathe, chest pain, unconscious,
  heavy bleeding, accident, poisoning, seizure, suicidal thoughts.
  "papa ko saans nahi aa rahi", "accident ho gaya hai"
- staff: asks for a person, reception, or the doctor personally. "kisi se baat karao"
- other: only a greeting ("hello?"), unclear, unrelated, or empty.

If the message could be an emergency, choose emergency.

Language: en for English, hi for Hindi or Devanagari, hinglish for Hindi and English mixed
in Roman script. If the latest message is too short to tell ("ok", "haan", "hello"),
keep the language used so far: {current_lang}."""


def router(current_lang: Lang) -> str:
    return ROUTER.format(current_lang=current_lang)


def greet(clinic: Clinic, lang: Lang) -> str:
    return (
        _persona(clinic, lang)
        + "\n\nThe call has just connected and the caller hasn't spoken yet. Greet them, "
        "say the clinic's name, and ask how you can help."
    )


def faq(
    clinic: Clinic,
    lang: Lang,
    doctors: list[Doctor],
    hours: dict[int, list[tuple[int, time, time]]],
    facts: dict[str, str],
) -> str:
    doctor_lines = "\n".join(
        f"- {d.name}, {d.specialty}, consultation fee {d.fee_inr} rupees. "
        f"Sits: {_format_hours(hours.get(d.id, []))}"
        for d in doctors
    )
    fact_lines = "\n".join(f"- {topic}: {fact}" for topic, fact in facts.items())
    return f"""{_persona(clinic, lang)}

Answer the caller's question using ONLY the facts below. If the answer isn't there, say
you don't have that information and offer to connect them to the front desk.

Clinic: {clinic.name}. Address: {clinic.address}. Phone: {clinic.phone}.
Doctors:
{doctor_lines}
Other facts:
{fact_lines}"""


def emergency(clinic: Clinic, lang: Lang) -> str:
    return (
        _persona(clinic, lang)
        + "\n\nThe caller may be describing a medical emergency. Calmly and clearly tell "
        "them to call 108 for an ambulance, or 112, right now, or go to the nearest "
        "hospital emergency. Nothing else: no questions, no appointments."
    )


_HANDOFF_REASON = {
    "book": "They want to book an appointment. Booking over this call isn't ready yet; "
    "the front desk will book it for them.",
    "reschedule": "They want to reschedule. The front desk will do it for them.",
    "cancel": "They want to cancel an appointment. The front desk will do it for them.",
    "staff": "They asked to speak to a person.",
    "other": "You couldn't understand what they need after a few tries.",
}


def handoff(clinic: Clinic, lang: Lang, intent: str | None) -> str:
    reason = _HANDOFF_REASON.get(intent or "other", _HANDOFF_REASON["other"])
    return (
        _persona(clinic, lang)
        + f"\n\n{reason} Tell the caller you're connecting them to the front desk now. "
        "One sentence."
    )


def clarify(clinic: Clinic, lang: Lang) -> str:
    return (
        _persona(clinic, lang)
        + "\n\nYou didn't understand what the caller needs, or it isn't something a clinic "
        "receptionist handles. Politely ask them to say it again, and mention you can help "
        "with appointments, timings, fees and doctors."
    )


def _format_hours(slots: list[tuple[int, time, time]]) -> str:
    if not slots:
        return "no fixed hours"
    return "; ".join(f"{_WEEKDAYS[day]} {start:%H:%M}-{end:%H:%M}" for day, start, end in slots)
