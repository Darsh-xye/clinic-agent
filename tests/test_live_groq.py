"""Real Groq calls. Skipped unless GROQ_API_KEY is set. Run: uv run pytest -m live -v

These check the router prompt on real Hinglish, so run them after changing prompts.
A failure here means the prompt (or the model) needs work, not that the graph is broken.
"""

import pytest
from langchain_core.messages import HumanMessage

from clinic_agent.config import get_settings
from clinic_agent.graph import prompts
from clinic_agent.llm.groq import GroqLLM

settings = get_settings()
KEY = settings.groq_api_key.get_secret_value() if settings.groq_api_key else ""

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not KEY, reason="GROQ_API_KEY not set"),
]


@pytest.fixture
def llm():
    return GroqLLM(KEY, settings.groq_model, timeout_s=15)


@pytest.mark.parametrize(
    ("text", "intent", "lang"),
    [
        ("Dr. Sharma ki fees kitni hai?", "faq", "hinglish"),
        ("clinic Sunday ko khula hai kya?", "faq", "hinglish"),
        ("What time does the clinic open?", "faq", "en"),
        ("क्लिनिक का पता क्या है?", "faq", "hi"),
        ("kal ke liye Dr. Mehta ka appointment chahiye", "book", "hinglish"),
        ("I need to cancel my appointment", "cancel", "en"),
        ("mera appointment parso kar do", "reschedule", "hinglish"),
        ("papa gir gaye hain aur hosh nahi aa raha", "emergency", "hinglish"),
        ("receptionist se baat karao", "staff", "hinglish"),
        ("aaj mausam kaisa hai?", "other", "hinglish"),
    ],
)
async def test_router_on_real_sentences(llm, text, intent, lang):
    decision = await llm.route(prompts.router("hinglish"), [HumanMessage(text)])
    assert (decision.intent, decision.lang) == (intent, lang)


async def test_reply_is_short_and_in_the_callers_language(llm):
    from clinic_agent.db import Clinic

    clinic = Clinic(
        1, "Shanti Family Clinic", "+91 79 0000 0000", "Ahmedabad", "hinglish", "Asia/Kolkata", 15
    )
    text = await llm.reply(
        prompts.greet(clinic, "hinglish"), [HumanMessage("(phone call connected)")]
    )
    assert "Shanti" in text
    assert len(text) < 300
