"""The fine-tuned intent classifier (XLM-RoBERTa base + LoRA): a fast path for the router.

With ROUTER=lora, the router node asks this model first. When it is confident, no
booking is in progress, and the intent needs nothing else from the caller's words
(emergency, staff, goodbye), the turn skips the LLM router call. Everything else goes
to the LLM router as before, which also reads the booking details, language and search
query that this model cannot.

"other" is never on the fast path: a confident but wrong "other" would hide an
emergency from the LLM router. Train with train/train_lora.py; compare with
train/compare_routers.py.
"""

import json
import re
from pathlib import Path
from typing import get_args

from clinic_agent.llm import Intent

BASE_MODEL = "FacebookAI/xlm-roberta-base"
INTENTS: list[str] = list(get_args(Intent))
FAST_PATH = {"emergency", "staff", "goodbye"}

# Common Roman-script Hindi words: one of them in a message means Hinglish, not English.
_HINGLISH_WORDS = {
    "hai", "hain", "kya", "ka", "ki", "ke", "ko", "se", "mein", "aur", "nahi", "nahin",
    "ji", "haan", "theek", "bas", "karo", "kar", "do", "baat", "mujhe", "mera", "meri",
    "aap", "kisi", "chahiye", "dhanyavaad", "shukriya", "rakhta", "rakhti", "achha",
    "gaye", "gayi", "raha", "rahi", "ho", "hua", "bhai", "papa", "mummy", "abhi",
}  # fmt: skip


def guess_lang(text: str, previous: str) -> str:
    """Language for a fast-path turn, from the script and a few common words. Short
    messages with no clue keep the call's language, as the router prompt does."""
    if re.search(r"[\u0900-\u097F]", text):
        return "hi"
    words = set(re.findall(r"[a-z]+", text.lower()))
    if words & _HINGLISH_WORDS:
        return "hinglish"
    return "en" if len(words) >= 3 else previous


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def read_tsv(path: Path) -> list[dict]:
    """intent <tab> language <tab> text; lines starting with # are comments."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            intent, lang, text = line.split("\t")
            rows.append({"intent": intent, "lang": lang, "text": text})
    return rows


class IntentClassifier:
    """Loads the base model and the LoRA adapter once; predict() runs on the CPU."""

    def __init__(self, adapter_dir: str) -> None:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        base = AutoModelForSequenceClassification.from_pretrained(
            BASE_MODEL, num_labels=len(INTENTS)
        )
        # merge_and_unload folds the LoRA matrices into the weights: plain, faster inference.
        self.model = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload().eval()

    def predict(self, text: str) -> tuple[str, float]:
        """(intent, confidence): confidence is the softmax probability of that intent."""
        with self._torch.no_grad():
            enc = self.tokenizer(text, truncation=True, max_length=64, return_tensors="pt")
            probs = self.model(**enc).logits.softmax(-1)[0]
        best = int(probs.argmax())
        return INTENTS[best], float(probs[best])


def fast_path(intent: str, confidence: float, threshold: float, state: dict) -> bool:
    """Skip the LLM router for this turn?"""
    return (
        intent in FAST_PATH
        and confidence >= threshold
        and not state.get("flow")
        and not state.get("awaiting_confirm")
    )
