"""Make the SYNTHETIC training set for the intent classifier.

    uv run python train/generate_data.py

An LLM (qwen/qwen3.8-27b on Groq: a different model family from the GPT-OSS router it
is compared with) writes caller messages for each intent and language. Every row is
marked "synthetic": true. The hand-written dev and test sets are never shown to it.

Then the script removes:
- exact duplicates inside the training set, and
- training messages too close to any dev or test message (near-duplicates: cosine
  similarity of character 3-5-gram TF-IDF vectors >= 0.8),
so the test set measures generalisation, not memory. Counts go to
data/intent/dedup_report.json.
"""

import asyncio
import json
import re
import sys
from pathlib import Path

from langchain_groq import ChatGroq
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, str(Path(__file__).parent.parent / "eval"))
from runner import QuotaExhausted, timed_call  # noqa: E402

from clinic_agent.config import get_settings  # noqa: E402
from clinic_agent.intent_model import read_tsv  # noqa: E402

DATA = Path(__file__).parent.parent / "data" / "intent"
OUT = DATA / "train_synthetic.jsonl"
GENERATOR = "qwen/qwen3.8-27b"
PER_BATCH = 30
BATCHES = 2  # per intent and language: 8 x 3 x 2 x 30 = 1440 messages before cleaning
NEAR_DUPLICATE = 0.8

INTENTS = {
    "faq": "asks a question about the clinic: opening hours, fees, doctors and what they "
    "treat, address, parking, payment, insurance, lab tests and how to prepare, vaccines, "
    "facilities, policies",
    "book": "wants a new appointment, maybe naming a doctor, a need (child, skin, fever), "
    "a day or a time",
    "reschedule": "wants to move an existing appointment to another day or time",
    "cancel": "wants to cancel an existing appointment",
    "emergency": "describes a medical emergency happening right now: not breathing, chest "
    "pain, unconscious, heavy bleeding, accident, poisoning, seizure, stroke signs, "
    "suicidal thoughts, a baby turning blue",
    "staff": "asks to talk to a person: reception, staff, manager, or the doctor directly",
    "goodbye": "is ending the call: thanks, that's all, bye",
    "other": "says something unclear, a bare greeting ('hello?'), filler sounds, a wrong "
    "number, or something unrelated to a clinic (weather, cricket, food, travel)",
}
LANGUAGES = {
    "en": "English, as spoken by Indian callers",
    "hi": "Hindi written in Devanagari script",
    "hinglish": "Hinglish: Hindi mixed with English words, written in Roman (English) letters",
}


class Messages(BaseModel):
    messages: list[str]


PROMPT = """Write {n} different things a caller might say to the phone receptionist of a
small family clinic in India, as their FIRST sentence on the call.

Every message must be one where the caller {meaning}.
Language: {language}.

Make them varied: short and long, polite and blunt, calm and stressed, some with small
spelling mistakes or filler words, different people (parents, elderly, young adults),
different details. Each message is one or two sentences. Batch {batch}: avoid repeating
the wording of a typical first batch."""


def normalise(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


async def generate() -> list[dict]:
    settings = get_settings()
    key = settings.groq_api_key.get_secret_value() if settings.groq_api_key else ""
    llm = ChatGroq(
        model=GENERATOR, api_key=key, temperature=0.9, timeout=120, max_retries=0,
        reasoning_effort="none",
    ).with_structured_output(Messages)  # fmt: skip
    done = set()
    rows = []
    if OUT.exists():
        rows = [json.loads(x) for x in OUT.read_text(encoding="utf-8").splitlines() if x]
        done = {(r["intent"], r["lang"], r["batch"]) for r in rows}
    with OUT.open("a", encoding="utf-8") as f:
        for intent, meaning in INTENTS.items():
            for lang, language in LANGUAGES.items():
                for batch in range(1, BATCHES + 1):
                    if (intent, lang, batch) in done:
                        continue
                    prompt = PROMPT.format(n=PER_BATCH, meaning=meaning, language=language,
                                           batch=batch)  # fmt: skip
                    try:
                        call = await timed_call(GENERATOR, lambda p=prompt: llm.ainvoke(p), 2500)
                    except QuotaExhausted as exc:
                        print(f"daily limit reached; rerun later to continue: {exc}")
                        return rows
                    for text in call["result"].messages:
                        row = {
                            "text": text.strip(),
                            "intent": intent,
                            "lang": lang,
                            "synthetic": True,
                            "generator": GENERATOR,
                            "batch": batch,
                        }
                        rows.append(row)
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    print(f"{intent} {lang} batch {batch}: {len(call['result'].messages)}")
    return rows


def clean(rows: list[dict]) -> tuple[list[dict], dict]:
    """Drop exact duplicates and near-duplicates of the dev and test sets."""
    held_out = read_tsv(DATA / "dev.tsv") + read_tsv(DATA / "test.tsv")
    seen, unique = set(), []
    for r in rows:
        key = normalise(r["text"])
        if key and key not in seen:
            seen.add(key)
            unique.append(r)
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(
        [r["text"] for r in unique + held_out]
    )
    sims = cosine_similarity(
        vectorizer.transform([r["text"] for r in unique]),
        vectorizer.transform([r["text"] for r in held_out]),
    )
    kept, dropped = [], []
    for r, row_sims in zip(unique, sims, strict=True):
        best = row_sims.argmax()
        if row_sims[best] >= NEAR_DUPLICATE:
            dropped.append({"train": r["text"], "held_out": held_out[best]["text"],
                            "similarity": round(float(row_sims[best]), 3)})  # fmt: skip
        else:
            kept.append({**r, "_closest": (float(row_sims[best]), held_out[best]["text"])})
    closest = sorted(kept, key=lambda r: r["_closest"][0], reverse=True)[:5]
    report_closest = [
        {"train": r["text"], "held_out": r["_closest"][1], "similarity": round(r["_closest"][0], 3)}
        for r in closest
    ]
    kept = [{k: v for k, v in r.items() if k != "_closest"} for r in kept]
    report = {
        "generated": len(rows),
        "exact_duplicates_removed": len(rows) - len(unique),
        "near_duplicates_of_dev_or_test_removed": len(dropped),
        "near_duplicate_threshold": NEAR_DUPLICATE,
        "kept": len(kept),
        "kept_per_intent": {i: sum(r["intent"] == i for r in kept) for i in INTENTS},
        "kept_per_language": {lang: sum(r["lang"] == lang for r in kept) for lang in LANGUAGES},
        "examples_removed": dropped[:30],
        "closest_kept_pairs": report_closest,  # the most similar train / held-out pairs left
    }
    return kept, report


def main() -> None:
    rows = asyncio.run(generate())
    kept, report = clean(rows)
    with (DATA / "train.jsonl").open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (DATA / "dedup_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in report.items() if k != "examples_removed"}, indent=2))


if __name__ == "__main__":
    main()
