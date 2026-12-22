"""The fine-tuned classifier's fast path in the router node. A fake classifier, so no
model is needed; train/compare_routers.py measures the real one."""

import pytest
from stub_llm import StubLLM
from test_graph import CLINIC, FakeClinicData

from clinic_agent.call import Call
from clinic_agent.graph import Context, build_graph
from clinic_agent.intent_model import INTENTS, fast_path, guess_lang


class FakeClassifier:
    def __init__(self, *predictions):
        self.predictions = list(predictions)  # (intent, confidence) per turn
        self.texts = []

    def predict(self, text):
        self.texts.append(text)
        return self.predictions.pop(0)


async def call_with(llm, classifier, threshold=0.9):
    context = Context(
        llm=llm, db=FakeClinicData(), clinic=CLINIC, intent_model=classifier,
        intent_threshold=threshold,
    )  # fmt: skip
    call = Call(build_graph(), context, "intent-call")
    await call.start()
    return call


def test_labels_are_the_routers_intents():
    assert INTENTS == ["faq", "book", "reschedule", "cancel", "emergency", "staff", "goodbye",
                       "other"]  # fmt: skip


@pytest.mark.parametrize("intent", ["staff", "goodbye", "emergency"])
async def test_confident_fast_path_intent_skips_the_llm_router(intent):
    llm = StubLLM()  # no route scripted: the LLM router must not run
    call = await call_with(llm, FakeClassifier((intent, 0.97)))

    await call.say("please connect me to the reception desk")

    assert call.state["intent"] == intent
    assert llm.calls_of("route") == []
    assert call.ended  # handoff, goodbye and emergency all end the call
    assert call.state["messages"][-1].text.startswith("reply")  # the LLM still speaks


async def test_low_confidence_goes_to_the_llm_router():
    llm = StubLLM(("faq", "en"))
    call = await call_with(llm, FakeClassifier(("goodbye", 0.6)))

    await call.say("ok and the timings?")

    assert len(llm.calls_of("route")) == 1
    assert call.state["intent"] == "faq"


@pytest.mark.parametrize("intent", ["faq", "book", "reschedule", "cancel", "other"])
async def test_other_intents_always_go_to_the_llm_router(intent):
    """They need details only the LLM reads (booking fields, search query), and a
    confident wrong "other" must never hide an emergency from the LLM."""
    llm = StubLLM(("faq", "en"))
    call = await call_with(llm, FakeClassifier((intent, 0.999)))

    await call.say("something")

    assert len(llm.calls_of("route")) == 1


async def test_no_fast_path_while_a_booking_is_open():
    llm = StubLLM(("book", "en"), ("book", "en"))
    call = await call_with(llm, FakeClassifier(("other", 0.5), ("goodbye", 0.99)))

    await call.say("I want an appointment")  # LLM: book → the booking form is open
    await call.say("thanks")  # classifier says goodbye, but a booking is in progress

    assert len(llm.calls_of("route")) == 2
    assert not call.ended


async def test_emergency_keywords_still_win_before_any_classifier():
    llm = StubLLM()
    classifier = FakeClassifier()
    call = await call_with(llm, classifier)

    await call.say("papa behosh ho gaye hain")

    assert classifier.texts == []  # entry() sent it to emergency before the router
    assert call.state["intent"] == "emergency"


def test_fast_path_rule():
    assert fast_path("staff", 0.95, 0.9, {"flow": None, "awaiting_confirm": False})
    assert not fast_path("staff", 0.85, 0.9, {"flow": None, "awaiting_confirm": False})
    assert not fast_path("other", 0.99, 0.9, {"flow": None, "awaiting_confirm": False})
    assert not fast_path("goodbye", 0.99, 0.9, {"flow": "book", "awaiting_confirm": False})
    assert not fast_path("goodbye", 0.99, 0.9, {"flow": None, "awaiting_confirm": True})


@pytest.mark.parametrize(
    ("text", "previous", "lang"),
    [
        ("रिसेप्शन से बात करवाइए", "en", "hi"),
        ("kisi insaan se baat karao", "en", "hinglish"),
        ("Can I speak to the front desk?", "hinglish", "en"),
        ("bye", "hinglish", "hinglish"),  # too short to tell: keep the call's language
    ],
)
def test_guess_lang(text, previous, lang):
    assert guess_lang(text, previous) == lang
