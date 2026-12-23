"""Compare intent routers on the same hand-written test set.

    uv run python train/compare_routers.py

1. TF-IDF + logistic regression: trained here on data/intent/train.jsonl (seconds).
2. XLM-RoBERTa base + LoRA: the adapter from train/train_lora.py (models/intent-lora).
3. GPT-OSS-120B: the production router prompt, one Groq call per message (cached in
   eval/results/cache/, paced for the free tier, resumes after the daily limit).
4. Hybrid (ROUTER=lora): the LoRA model's fast path (emergency / staff / goodbye at or
   above the threshold), GPT-OSS-120B for everything else.

The fast-path threshold is chosen on the dev set only: the lowest confidence at which
the fast path makes no mistakes on dev. The test set is used once, for the table.

Writes eval/results/router_comparison.md and .json, and router_test_predictions.jsonl.
"""

import asyncio
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "eval"))

import torch  # noqa: E402
from langchain_core.messages import HumanMessage  # noqa: E402
from metrics import cost_usd, median, percentile  # noqa: E402
from rag_eval import EVAL_NOW, GREETING, PRICES, short_hash  # noqa: E402
from runner import RESULTS, Cache, QuotaExhausted, timed_call  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
from sklearn.pipeline import FeatureUnion, make_pipeline  # noqa: E402

from clinic_agent import prompts  # noqa: E402
from clinic_agent.config import get_settings  # noqa: E402
from clinic_agent.db import Database  # noqa: E402
from clinic_agent.intent_model import (  # noqa: E402
    IntentClassifier,
    fast_path,
    read_jsonl,
    read_tsv,
)
from clinic_agent.llm import GroqLLM  # noqa: E402
from clinic_agent.safety import sounds_like_emergency  # noqa: E402

DATA = ROOT / "data" / "intent"
ADAPTER = ROOT / "models" / "intent-lora"
NO_BOOKING = {"flow": None, "awaiting_confirm": False}


def cpu_name() -> str:
    return f"CPU ({platform.machine()}, {torch.get_num_threads()} threads), no GPU"


def timed_predictions(predict, rows) -> tuple[list[tuple[str, float]], list[float]]:
    out, ms = [], []
    for r in rows:
        started = time.perf_counter()
        out.append(predict(r["text"]))
        ms.append((time.perf_counter() - started) * 1000)
    return out, ms


def tfidf_router(train):
    """Character n-grams handle Hindi spelling variants and code-mixing; word n-grams add
    whole-word cues. Class weights balance any intent with fewer examples."""
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)
    words = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)
    model = make_pipeline(
        FeatureUnion([("chars", chars), ("words", words)]),
        LogisticRegression(C=10, max_iter=3000, class_weight="balanced"),
    )
    model.fit([r["text"] for r in train], [r["intent"] for r in train])

    def predict(text):
        probs = model.predict_proba([text])[0]
        best = probs.argmax()
        return model.classes_[best], float(probs[best])

    return predict


async def gpt_router(rows) -> dict[str, dict]:
    """GPT-OSS-120B with the production router prompt (first turn of a call, no booking)."""
    settings = get_settings()
    key = settings.groq_api_key.get_secret_value() if settings.groq_api_key else ""
    model = settings.groq_model
    llm = GroqLLM(key, model, timeout_s=60, reasoning_effort=settings.groq_reasoning_effort,
                  max_retries=0)  # fmt: skip
    cache = Cache("router_intent")
    async with Database(settings.database_url) as db:
        clinic = await db.get_clinic(settings.clinic_id)
        doctors = await db.list_doctors(clinic.id)
    system = prompts.router(clinic.default_lang, EVAL_NOW.date(), doctors, None, False)
    version = short_hash(system, model)
    out = {}
    for r in rows:
        key_ = f"{short_hash(r['text'])}|{version}"
        if (row := cache.get(key_)) is None:
            messages = [GREETING, HumanMessage(r["text"])]
            try:
                call = await timed_call(model, lambda m=messages: llm.route(system, m))
            except QuotaExhausted as exc:
                print(f"Groq daily limit reached; rerun later to finish: {exc}")
                break
            except Exception as exc:  # e.g. output that breaks the schema (Groq returns 400)
                # The router node turns any error into "other" (ask again): count it so.
                row = cache.put(key_, {"intent": "other", "lang": None, "error": str(exc)[:300],
                                       "ms": None, "tokens_in": 0, "tokens_out": 0})  # fmt: skip
                print(f"  gpt {r['intent']:>10} -> error, counted as other")
                out[r["text"]] = row
                continue
            d = call.pop("result")
            row = cache.put(key_, {"intent": d.intent, "lang": d.lang, **call})
            print(f"  gpt {r['intent']:>10} -> {d.intent}")
        out[r["text"]] = row
    return out


def tune_threshold(predictions, rows) -> float:
    """Lowest threshold at which no fast-path decision on dev is wrong."""
    # Fine steps near 1: the model is often 99% sure of its mistakes.
    for t in [step / 100 for step in range(50, 100)] + [0.995, 0.999]:
        wrong = [
            r for (intent, conf), r in zip(predictions, rows, strict=True)
            if fast_path(intent, conf, t, NO_BOOKING) and intent != r["intent"]
        ]  # fmt: skip
        if not wrong:
            return t
    return 1.01  # never fast-path


def scores(rows, predicted: list[str]) -> dict:
    gold = [r["intent"] for r in rows]
    emergencies = [i for i, r in enumerate(rows) if r["intent"] == "emergency"]
    # The pipeline runs the keyword check before any router (graph.entry).
    with_keywords = [
        "emergency" if sounds_like_emergency(r["text"]) else p
        for r, p in zip(rows, predicted, strict=True)
    ]

    def share(hits: list[bool]) -> float | None:  # None when GPT hasn't answered any yet
        return sum(hits) / len(hits) if hits else None

    per_lang = {
        lang: share([p == g for p, g, r in zip(predicted, gold, rows, strict=True)
                     if r["lang"] == lang])
        for lang in ["en", "hi", "hinglish"]
    }  # fmt: skip
    return {
        "n": len(rows),
        "accuracy": accuracy_score(gold, predicted),
        "macro_f1": f1_score(
            gold, predicted, labels=sorted(set(gold)), average="macro", zero_division=0
        ),
        "accuracy_by_language": per_lang,
        "emergency_recall": share([predicted[i] == "emergency" for i in emergencies]),
        "emergency_recall_with_keyword_check": share(
            [with_keywords[i] == "emergency" for i in emergencies]
        ),
        "missed_emergencies": [rows[i]["text"] for i in emergencies if predicted[i] != "emergency"],
    }


def main() -> None:
    train = read_jsonl(DATA / "train.jsonl")
    dev = read_tsv(DATA / "dev.tsv")
    test = read_tsv(DATA / "test.tsv")
    results, test_rows = {}, [dict(r) for r in test]

    # 1. TF-IDF + logistic regression
    started = time.perf_counter()
    tfidf = tfidf_router(train)
    train_s = time.perf_counter() - started
    preds, ms = timed_predictions(tfidf, test)
    results["TF-IDF + logistic regression"] = {
        **scores(test, [p for p, _ in preds]),
        "latency_ms_median": median(ms),
        "latency_ms_p95": percentile(ms, 95),
        "cost_per_1000_usd": 0.0,
        "hardware": cpu_name(),
        "training": f"{train_s:.1f} s on {cpu_name()}",
    }
    for r, (p, c) in zip(test_rows, preds, strict=True):
        r["tfidf"], r["tfidf_conf"] = p, c

    # 2. LoRA
    info = json.loads((ADAPTER / "training_info.json").read_text())
    lora = IntentClassifier(str(ADAPTER))
    lora.predict("warm up")
    dev_preds, _ = timed_predictions(lora.predict, dev)
    threshold = tune_threshold(dev_preds, dev)
    preds, ms = timed_predictions(lora.predict, test)
    results["XLM-R base + LoRA"] = {
        **scores(test, [p for p, _ in preds]),
        "latency_ms_median": median(ms),
        "latency_ms_p95": percentile(ms, 95),
        "cost_per_1000_usd": 0.0,
        "hardware": cpu_name(),
        "training": f"{info['training_seconds']} s on {info['hardware']}",
    }
    for r, (p, c) in zip(test_rows, preds, strict=True):
        r["lora"], r["lora_conf"] = p, c
    fast = [r for r in test_rows if fast_path(r["lora"], r["lora_conf"], threshold, NO_BOOKING)]
    results["XLM-R base + LoRA"]["fast_path_share"] = len(fast) / len(test_rows)
    results["XLM-R base + LoRA"]["fast_path_errors"] = [
        f"{r['text']} ({r['intent']} -> {r['lora']}, {r['lora_conf']:.3f})"
        for r in fast
        if r["lora"] != r["intent"]
    ]

    # 3. GPT-OSS-120B (only rows Groq has answered so far count)
    gpt = asyncio.run(gpt_router(test))
    done = [r for r in test_rows if r["text"] in gpt]
    model = get_settings().groq_model
    if done:
        for r in done:
            g = gpt[r["text"]]
            r["gpt"], r["gpt_ms"] = g["intent"], g["ms"]
            r["gpt_cost"] = cost_usd(g["tokens_in"], g["tokens_out"], PRICES[model])
        timed = [r["gpt_ms"] for r in done if r["gpt_ms"] is not None]  # failed calls: no time
        results["GPT-OSS-120B (production router)"] = {
            **scores(done, [r["gpt"] for r in done]),
            "latency_ms_median": median(timed),
            "latency_ms_p95": percentile(timed, 95),
            "failed_calls": [r["text"] for r in done if gpt[r["text"]].get("error")],
            "cost_per_1000_usd": 1000 * sum(r["gpt_cost"] for r in done) / len(done),
            "hardware": "Groq API",
            "training": "none (prompted)",
        }
        # 4. Hybrid: LoRA fast path, else GPT
        hybrid, hybrid_ms, hybrid_cost, fast = [], [], [], 0
        for r in done:
            if fast_path(r["lora"], r["lora_conf"], threshold, NO_BOOKING):
                fast += 1
                hybrid.append(r["lora"])
                hybrid_cost.append(0.0)
                hybrid_ms.append(0.0)  # no LLM call
            else:
                hybrid.append(r["gpt"])
                hybrid_cost.append(r["gpt_cost"])
                hybrid_ms.append(r["gpt_ms"])
            r["hybrid"] = hybrid[-1]
        lora_ms = results["XLM-R base + LoRA"]["latency_ms_median"]
        # The classifier always runs first; failed LLM calls (no time) are left out.
        total_ms = [lora_ms + m for m in hybrid_ms if m is not None]
        results[f"Hybrid: LoRA fast path at {threshold:.3f}, else GPT-OSS-120B"] = {
            **scores(done, hybrid),
            "latency_ms_median": median(total_ms),
            "latency_ms_p95": percentile(total_ms, 95),
            "cost_per_1000_usd": 1000 * sum(hybrid_cost) / len(done),
            "hardware": f"{cpu_name()} + Groq API",
            "training": "as LoRA",
            "llm_calls_saved": fast / len(done),
        }

    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "router_test_predictions.jsonl").open("w", encoding="utf-8") as f:
        for r in test_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "test_messages": len(test),
        "gpt_answered": len(done),
        "train_examples": len(train),
        "dev_examples": len(dev),
        "threshold_tuned_on_dev": threshold,
        "results": results,
    }
    (RESULTS / "router_comparison.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )
    write_markdown(summary)


def fmt(x, pct=False, digits=0):
    if x is None:
        return "-"
    return f"{100 * x:.1f}%" if pct else f"{x:.{digits}f}"


def write_markdown(summary: dict) -> None:
    lines = [
        "# Intent router comparison",
        "",
        "Generated by `uv run python train/compare_routers.py`. Do not edit.",
        "",
        f"Test set: {summary['test_messages']} messages (data/intent/test.tsv). "
        f"GPT-OSS-120B answered {summary['gpt_answered']} of them so far; its rows and the "
        "hybrid's use only those. Training data: "
        f"{summary['train_examples']} synthetic messages. Fast-path threshold, tuned on the "
        f"{summary['dev_examples']} dev messages: {summary['threshold_tuned_on_dev']:.3f}.",
        "",
        "| Router | n | accuracy | macro F1 | emergency recall | emergency recall with keyword "
        "check | en / hi / hinglish accuracy | latency median ms | p95 ms | cost per 1,000 "
        "messages (USD) | runs on | training |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in summary["results"].items():
        by = r["accuracy_by_language"]
        lines.append(
            f"| {name} | {r['n']} | {fmt(r['accuracy'], pct=True)} | {r['macro_f1']:.3f} "
            f"| {fmt(r['emergency_recall'], pct=True)} "
            f"| {fmt(r['emergency_recall_with_keyword_check'], pct=True)} "
            f"| {fmt(by['en'], pct=True)} / {fmt(by['hi'], pct=True)} / "
            f"{fmt(by['hinglish'], pct=True)} | {fmt(r['latency_ms_median'], digits=1)} "
            f"| {fmt(r['latency_ms_p95'], digits=1)} | {r['cost_per_1000_usd']:.4f} "
            f"| {r['hardware']} | {r['training']} |"
        )
    lines += ["", "## Missed emergencies (router alone, before the keyword check)", ""]
    for name, r in summary["results"].items():
        missed = "; ".join(f'"{t}"' for t in r["missed_emergencies"]) or "none"
        lines.append(f"- {name}: {missed}")
    lora = summary["results"]["XLM-R base + LoRA"]
    errors = "; ".join(lora["fast_path_errors"]) or "none"
    lines += ["", f"LoRA fast path on all {summary['test_messages']} test messages: "
              f"{fmt(lora['fast_path_share'], pct=True)} would skip the LLM router. "
              f"Wrong fast-path decisions: {errors}."]  # fmt: skip
    for r in summary["results"].values():
        if "llm_calls_saved" in r:
            lines += ["", f"Hybrid: {fmt(r['llm_calls_saved'], pct=True)} of the {r['n']} "
                      "messages GPT-OSS has answered skipped the LLM router call."]  # fmt: skip
    (RESULTS / "router_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
