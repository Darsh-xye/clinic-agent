"""RAG evaluation: retrieval ablation, answer quality, refusals, latency and cost.

    uv run python eval/rag_eval.py --split test

Needs Postgres (docker compose up -d), the models (uv run clinic-agent ingest) and
GROQ_API_KEY. Steps, in order:

1. router     the real router on every question: intent, language, English search query
2. retrieval  each search set-up (vector / + full-text / + reranker, raw or rewritten
              query): recall@5, MRR, search latency. No LLM calls: the router's queries
              come from step 1.
3. answers    the production faq path (graph.faq_from_documents) on every question
4. judge      gpt-oss-20b grades each answer: correctness and faithfulness
5. summary    eval/results/rag_<split>_summary.md and .json, rag_<split>_raw.jsonl

LLM results are cached (eval/results/cache/), so rerunning the command rebuilds the
tables from the cache and only calls Groq for what is missing. Delete the cache to
measure again from scratch. Run --split dev while tuning; --split test only for the
final numbers.
"""

import argparse
import asyncio
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from metrics import (
    CORRECTNESS_SCORE,
    agreement,
    cost_usd,
    mean,
    median,
    percentile,
    recall_at_k,
    reciprocal_rank,
)
from pydantic import BaseModel, Field
from runner import RESULTS, Cache, QuotaExhausted, timed_call

from clinic_agent import prompts, rag
from clinic_agent.config import get_settings
from clinic_agent.db import Database
from clinic_agent.graph import Context, faq_from_documents
from clinic_agent.llm import GroqLLM

HERE = Path(__file__).parent
QUESTIONS = HERE / "rag_questions.jsonl"
HUMAN_LABELS = HERE / "human_labels.jsonl"
PRICES = json.loads((HERE / "prices.json").read_text())["usd_per_million_tokens"]
JUDGE_MODEL = "openai/gpt-oss-20b"  # a different model from the one being graded
LANGS = ["en", "hi", "hinglish"]

# A fixed "today" (a Monday), so the router prompt, and so the cache key, is the same on
# every run. No question depends on the date.
EVAL_NOW = datetime(2027, 1, 4, 9, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
# The greeting the caller has just heard. Fixed, so it costs no LLM call.
GREETING = AIMessage(
    "Namaste, Shanti Family Clinic mein aapka swagat hai. Main aapki kaise madad kar sakti hoon?"
)


@dataclass(frozen=True)
class SearchSetup:
    name: str
    use_vector: bool
    use_fts: bool
    rerank: bool
    query_mode: str
    candidates: int = 20


SETUPS = [
    SearchSetup("vector, raw query", True, False, False, "raw"),
    SearchSetup("vector + fts, raw query", True, True, False, "raw"),
    SearchSetup("vector + fts + rerank, raw query", True, True, True, "raw"),
    SearchSetup("vector, rewrite + raw query", True, False, False, "both"),
    SearchSetup("vector + fts, rewrite + raw query", True, True, False, "both"),
    SearchSetup("vector + fts + rerank, rewrite + raw query", True, True, True, "both"),
    SearchSetup(
        "vector + fts + rerank (10 candidates), rewrite + raw query", True, True, True, "both", 10
    ),
]


class Verdict(BaseModel):
    correctness: Literal["correct", "partial", "incorrect"]
    faithful: bool = Field(description="every fact in the answer is in the given information")
    reason: str = Field(description="one short sentence")


JUDGE_PROMPT = """You grade answers given by a clinic's phone receptionist.

Question: {question}
Expected answer (written by a person; it may be in another language): {expected}
Can the question be answered from the clinic's information? {answerable}

Information the receptionist was given:
{context}

Receptionist's answer: {answer}

Grade it:
- correctness: "correct" if it gives the same key facts as the expected answer (wording
  and language may differ); "partial" if some key facts are right but some are missing
  or wrong; "incorrect" otherwise. If the question cannot be answered from the clinic's
  information, "correct" means the receptionist declines (says it doesn't know or offers
  the front desk) without inventing facts.
- faithful: true if every fact in the answer is supported by the information given. A
  decline or an offer to transfer the call is faithful. false if it states anything that
  is not in the information.
- reason: one short sentence."""


QUOTA_USED_UP: set[str] = set()  # models whose daily limit is reached in this run


def quota_hit(model: str, exc: Exception) -> None:
    """Daily limit reached: skip this model's remaining calls, keep what is done."""
    if model not in QUOTA_USED_UP:
        print(f"\nGroq's daily limit for {model} is used up; rerun later to continue.\n{exc}\n")
    QUOTA_USED_UP.add(model)


def load_questions(split: str) -> list[dict]:
    rows = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines()]
    return [r for r in rows if split == "all" or r["split"] == split]


def doc_relevant(q: dict) -> list[str]:
    """Relevant documents for retrieval metrics: SQL facts aren't in the search index."""
    return [s for s in q["relevant_sources"] if s != prompts.CLINIC_RECORDS]


def short_hash(*parts: str) -> str:
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:12]


def script_ok(text: str, lang: str) -> bool:
    """Does the reply use the caller's script? Hindi: mostly Devanagari letters.
    English and Hinglish: mostly Roman letters."""
    deva = len(re.findall(r"[\u0900-\u097F]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    return deva > latin if lang == "hi" else latin > deva


# ---------- Step 1: router ----------


async def run_router(questions, llm, db, clinic, model) -> dict[str, dict]:
    cache = Cache("router")
    doctors = await db.list_doctors(clinic.id)
    system = prompts.router(clinic.default_lang, EVAL_NOW.date(), doctors, None, False)
    version = short_hash(system, model)
    out = {}
    for q in questions:
        key = f"{q['id']}|{version}"
        if (row := cache.get(key)) is None:
            if model in QUOTA_USED_UP:
                continue
            messages = [GREETING, HumanMessage(q["question"])]
            try:
                call = await timed_call(model, lambda m=messages: llm.route(system, m))
            except QuotaExhausted as exc:
                quota_hit(model, exc)
                continue
            d = call.pop("result")
            row = cache.put(
                key,
                {"intent": d.intent, "lang": d.lang, "search_query": d.search_query, **call},
            )
            print(f"  router {q['id']}: {d.intent} {d.lang} {d.search_query!r}")
        out[q["id"]] = row
    return out


# ---------- Step 2: retrieval ablation ----------


async def run_retrieval(questions, routes, db, clinic, embedder, reranker) -> dict:
    # Load both models before timing anything: loading takes seconds, once per process.
    await rag.Retriever(db, embedder, reranker).warm_up()
    results = {}
    for setup in SETUPS:
        r = rag.Retriever(
            db,
            embedder,
            reranker if setup.rerank else None,
            use_vector=setup.use_vector,
            use_fts=setup.use_fts,
            candidates=setup.candidates,
            top_k=setup.candidates,  # keep the whole ranking for MRR
            query_mode=setup.query_mode,
        )
        rows = []
        for q in questions:
            relevant = doc_relevant(q)
            if not relevant:
                continue
            route = routes.get(q["id"])
            if setup.query_mode != "raw" and route is None:
                continue  # router result missing (daily limit): leave this one out
            query = r.query_for(q["question"], route and route["search_query"])
            found = await r.search(clinic.id, query)
            ranked = [c.doc_id for c in found.chunks]
            rows.append(
                {
                    "id": q["id"],
                    "language": q["language"],
                    "recall@5": recall_at_k(ranked, relevant, 5),
                    "rr": reciprocal_rank(ranked, relevant),
                    "search_ms": sum(found.timings_ms.values()),
                    "top5": ranked[:5],
                }
            )
        results[setup.name] = rows
        print(f"  retrieval {setup.name}: {len(rows)} questions")
    return results


# ---------- Step 3: answers ----------


class RecordingLLM:
    """Passes answer() to the real LLM and keeps what it saw and returned."""

    def __init__(self, llm: GroqLLM) -> None:
        self.llm = llm
        self.system = self.result = self.error = None

    async def answer(self, system, messages):
        self.system, self.error = system, None
        try:
            self.result = await self.llm.answer(system, messages)
        except Exception as exc:
            self.error = exc
            raise
        return self.result


class RecordingRetriever:
    def __init__(self, retriever: rag.Retriever) -> None:
        self.retriever = retriever
        self.query_mode = retriever.query_mode
        self.found = None

    def query_for(self, caller_text, search_query):
        return self.retriever.query_for(caller_text, search_query)

    async def search(self, clinic_id, query):
        self.found = await self.retriever.search(clinic_id, query)
        return self.found


async def run_answers(questions, routes, llm, db, clinic, retriever, setup_name, model):
    cache = Cache("answers")
    rec_llm, rec_ret = RecordingLLM(llm), RecordingRetriever(retriever)
    context = Context(llm=rec_llm, db=db, clinic=clinic, retriever=rec_ret)
    out = {}
    for q in questions:
        route = routes.get(q["id"])
        if route is None:
            continue
        key = f"{q['id']}|{setup_name}|{model}|{route['key']}"
        if (row := cache.get(key)) is None:
            state = {
                "messages": [GREETING, HumanMessage(q["question"])],
                "lang": route["lang"],
                "search_query": route["search_query"],
            }

            async def make_call(state=state):
                update = await faq_from_documents(state, context)
                if rec_llm.error is not None:
                    raise rec_llm.error  # let timed_call see rate limits
                return update

            if model in QUOTA_USED_UP:
                continue
            try:
                call = await timed_call(model, make_call, expected_tokens=3000)
            except QuotaExhausted as exc:
                quota_hit(model, exc)
                continue
            update = call.pop("result")
            found = rec_ret.found
            search_ms = sum(found.timings_ms.values()) if found else 0.0
            context_text = rec_llm.system.split("<clinic-records", 1)[-1]
            row = cache.put(
                key,
                {
                    "answer": update["messages"][-1].text,
                    "sources": update.get("sources", []),
                    "answerable": rec_llm.result.answerable,
                    "retrieved": [c.doc_id for c in found.chunks] if found else [],
                    "context": "<clinic-records" + context_text,
                    "search_ms": search_ms,
                    "answer_ms": round(call["ms"] - search_ms),
                    "tokens_in": call["tokens_in"],
                    "tokens_out": call["tokens_out"],
                    "rate_limit_retries": call["rate_limit_retries"],
                },
            )
            print(f"  answer {q['id']}: {row['answer'][:70]!r}")
        out[q["id"]] = row
    return out


# ---------- Step 4: judge ----------


async def run_judge(questions, answers) -> dict[str, dict]:
    cache = Cache("judge")
    settings = get_settings()
    key_ = settings.groq_api_key.get_secret_value() if settings.groq_api_key else ""
    judge = ChatGroq(
        model=JUDGE_MODEL,
        api_key=key_,
        temperature=0,
        timeout=60,
        max_retries=0,
        reasoning_effort="low",
    ).with_structured_output(Verdict)
    out = {}
    for q in questions:
        a = answers.get(q["id"])
        if a is None:
            continue
        key = f"{q['id']}|{JUDGE_MODEL}|{short_hash(a['answer'], a['context'], JUDGE_PROMPT)}"
        if (row := cache.get(key)) is None:
            prompt = JUDGE_PROMPT.format(
                question=q["question"],
                expected=q["expected_answer"],
                answerable="yes" if q["answerable"] else "no",
                context=a["context"],
                answer=a["answer"],
            )
            if JUDGE_MODEL in QUOTA_USED_UP:
                continue
            try:
                call = await timed_call(
                    JUDGE_MODEL, lambda p=prompt: judge.ainvoke([SystemMessage(p)]), 2500
                )
            except QuotaExhausted as exc:
                quota_hit(JUDGE_MODEL, exc)
                continue
            v = call.pop("result")
            row = cache.put(
                key,
                {"correctness": v.correctness, "faithful": v.faithful, "reason": v.reason, **call},
            )
            print(f"  judge {q['id']}: {v.correctness} faithful={v.faithful}")
        out[q["id"]] = row
    return out


# ---------- Step 5: summary ----------


def fmt(x, digits=2, pct=False):
    if x is None:
        return "-"
    return f"{100 * x:.0f}%" if pct else f"{x:.{digits}f}"


def retrieval_table(retrieval: dict) -> list[str]:
    lines = [
        "| Search set-up | n | recall@5 | MRR | en R@5 / MRR | hi R@5 / MRR | hinglish R@5 / MRR "
        "| search ms median | p95 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, rows in retrieval.items():
        by = {
            lang: f"{fmt(mean([r['recall@5'] for r in rows if r['language'] == lang]))} / "
            f"{fmt(mean([r['rr'] for r in rows if r['language'] == lang]))}"
            for lang in LANGS
        }
        ms = [r["search_ms"] for r in rows]
        lines.append(
            f"| {name} | {len(rows)} | {fmt(mean([r['recall@5'] for r in rows]))} | "
            f"{fmt(mean([r['rr'] for r in rows]))} | {by['en']} | {by['hi']} | {by['hinglish']} "
            f"| {fmt(median(ms), 0)} | {fmt(percentile(ms, 95), 0)} |"
        )
    return lines


def answer_rows(questions, routes, answers, verdicts, model) -> list[dict]:
    rows = []
    for q in questions:
        a, v, r = answers.get(q["id"]), verdicts.get(q["id"]), routes.get(q["id"])
        if a is None or v is None:
            continue
        cost = cost_usd(r["tokens_in"], r["tokens_out"], PRICES[model]) + cost_usd(
            a["tokens_in"], a["tokens_out"], PRICES[model]
        )
        rows.append(
            {
                **q,
                "routed_intent": r["intent"],
                "routed_lang": r["lang"],
                "search_query": r["search_query"],
                **{k: a[k] for k in ("answer", "sources", "retrieved", "search_ms", "answer_ms")},
                "predicted_answerable": a["answerable"],
                "judge_correctness": v["correctness"],
                "judge_faithful": v["faithful"],
                "judge_reason": v["reason"],
                "router_ms": r["ms"],
                "turn_ms": r["ms"] + a["search_ms"] + a["answer_ms"],
                "cost_usd": cost,
                "script_ok": script_ok(a["answer"], q["language"]),
            }
        )
    return rows


def answer_table(rows: list[dict]) -> list[str]:
    lines = [
        "| Language | n | correctness | faithfulness | refusal accuracy | declined unanswerable "
        "| answered answerable | routed to faq | reply in caller's script | turn ms median | p95 "
        "| cost / query (USD) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for lang in [*LANGS, "all"]:
        sub = [r for r in rows if lang == "all" or r["language"] == lang]
        if not sub:
            continue
        unans = [r for r in sub if not r["answerable"]]
        ans = [r for r in sub if r["answerable"]]
        ms = [r["turn_ms"] for r in sub]
        lines.append(
            f"| {lang} | {len(sub)} "
            f"| {fmt(mean([CORRECTNESS_SCORE[r['judge_correctness']] for r in sub]))} "
            f"| {fmt(mean([float(r['judge_faithful']) for r in sub]), pct=True)} "
            f"| {fmt(mean([float(r['predicted_answerable'] == r['answerable']) for r in sub]), pct=True)} "  # noqa: E501
            f"| {fmt(mean([float(not r['predicted_answerable']) for r in unans]), pct=True)} "
            f"| {fmt(mean([float(r['predicted_answerable']) for r in ans]), pct=True)} "
            f"| {fmt(mean([float(r['routed_intent'] == 'faq') for r in sub]), pct=True)} "
            f"| {fmt(mean([float(r['script_ok']) for r in sub]), pct=True)} "
            f"| {fmt(median(ms), 0)} | {fmt(percentile(ms, 95), 0)} "
            f"| {fmt(mean([r['cost_usd'] for r in sub]), 6)} |"
        )
    return lines


def judge_agreement(rows: list[dict]) -> tuple[list[str], dict]:
    """Compare the LLM judge with the human labels in eval/human_labels.jsonl."""
    if not HUMAN_LABELS.exists():
        return ["No human labels yet (eval/human_labels.jsonl): agreement not measured."], {}
    labels = {}
    for line in HUMAN_LABELS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("human_correctness"):
                labels[row["id"]] = row
    judged = [r for r in rows if r["id"] in labels]
    corr = agreement(
        [(r["judge_correctness"], labels[r["id"]]["human_correctness"]) for r in judged]
    )
    faith = agreement(
        [
            (str(r["judge_faithful"]), str(labels[r["id"]]["human_faithful"]))
            for r in judged
            if labels[r["id"]].get("human_faithful") is not None
        ]
    )
    lines = [
        "| Label | answers compared | agreement | Cohen's kappa |",
        "|---|---|---|---|",
        f"| correctness | {corr['n']} | {fmt(corr['agreement'], pct=True)} "
        f"| {fmt(corr['kappa'])} |",
        f"| faithfulness | {faith['n']} | {fmt(faith['agreement'], pct=True)} "
        f"| {fmt(faith['kappa'])} |",
    ]
    if corr["n"] < 20:
        lines.append(f"\nOnly {corr['n']} answers are labelled by a person; 20 are needed.")
    return lines, {"correctness": corr, "faithfulness": faith}


def write_label_sheet(split: str, rows: list[dict]) -> None:
    """Answers for a person to label, to check the judge: every answer in the split."""
    path = RESULTS / f"to_label_{split}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(
                json.dumps(
                    {
                        "id": r["id"],
                        "question": r["question"],
                        "expected_answer": r["expected_answer"],
                        "answerable": r["answerable"],
                        "answer": r["answer"],
                        "human_correctness": None,  # correct | partial | incorrect
                        "human_faithful": None,  # true | false
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def load_retrieval(split: str) -> dict:
    path = RESULTS / f"rag_{split}_retrieval.jsonl"
    retrieval: dict[str, list] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            retrieval.setdefault(row.pop("setup"), []).append(row)
    return retrieval


def write_summary(split, setup_name, model, retrieval, rows, n_questions) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / f"rag_{split}_raw.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (RESULTS / f"rag_{split}_retrieval.jsonl").open("w", encoding="utf-8") as f:
        for name, items in retrieval.items():
            for r in items:
                f.write(json.dumps({"setup": name, **r}, ensure_ascii=False) + "\n")
    write_label_sheet(split, rows)
    agree_lines, agree = judge_agreement(rows)
    s = get_settings()
    lines = [
        f"# RAG evaluation: {split} split",
        "",
        "Generated by `uv run python eval/rag_eval.py --split " + split + "`. Do not edit.",
        "",
        f"Questions in split: {n_questions}. Answer model: `{model}`. Judge: `{JUDGE_MODEL}`. "
        f"Embeddings: `{s.embed_model}`. Reranker: `{s.rerank_model}`. "
        f"Answer path search set-up: `{setup_name}`, top {s.rag_top_k} chunks to the LLM. "
        "Hardware for search: this machine's CPU, no GPU.",
        "",
        "## Retrieval ablation",
        "",
        "Answerable questions with at least one relevant document (questions answered only "
        "from SQL are left out). Recall@5: share of relevant documents in the top 5 chunks. "
        "MRR: 1 / rank of the first relevant document.",
        "",
        *retrieval_table(retrieval),
        "",
        "## Answers",
        "",
        f"{len(rows)} of {n_questions} questions answered and judged. Correctness: judge's "
        "score, correct = 1, partial = 0.5. Refusal accuracy: the answerable flag matches "
        "the label. Turn = router + search + answer, without rate-limit waits. Cost: Groq "
        "prices in eval/prices.json; the judge is not included.",
        "",
        *answer_table(rows),
        "",
        "## LLM judge against human labels",
        "",
        *agree_lines,
        "",
    ]
    (RESULTS / f"rag_{split}_summary.md").write_text("\n".join(lines), encoding="utf-8")
    summary = {"split": split, "answered": len(rows), "questions": n_questions, "agreement": agree}
    (RESULTS / f"rag_{split}_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n".join(lines))


# ---------- Main ----------


async def main(split: str, steps: list[str]) -> int:
    settings = get_settings()
    key = settings.groq_api_key.get_secret_value() if settings.groq_api_key else ""
    model = settings.groq_model
    llm = GroqLLM(key, model, timeout_s=60, reasoning_effort=settings.groq_reasoning_effort,
                  max_retries=0)  # fmt: skip
    questions = load_questions(split)

    async with Database(settings.database_url) as db:
        clinic = await db.get_clinic(settings.clinic_id)
        embedder = rag.Embedder(settings.embed_model)
        reranker = rag.Reranker(settings.rerank_model)
        await db.run_script((HERE.parent / "db" / "003_rag.sql").read_text())
        stats = await rag.ingest(db, embedder, clinic.id, rag.read_docs(settings.docs_dir))
        print(f"documents: {stats}")

        answers, verdicts, retrieval = {}, {}, {}
        setup_name = (
            f"vector={settings.rag_vector} fts={settings.rag_fts} rerank={settings.rag_rerank} "
            f"query={settings.rag_query} candidates={settings.rag_candidates}"
        )
        production = rag.Retriever(
            db,
            embedder,
            reranker if settings.rag_rerank else None,
            use_vector=settings.rag_vector,
            use_fts=settings.rag_fts,
            candidates=settings.rag_candidates,
            top_k=settings.rag_top_k,
            min_score=settings.rag_min_score,
            query_mode=settings.rag_query,
        )
        routes = await run_router(questions, llm, db, clinic, model)
        if "retrieval" in steps:
            retrieval = await run_retrieval(questions, routes, db, clinic, embedder, reranker)
        else:
            retrieval = load_retrieval(split)  # keep the last ablation in the summary
        if "answers" in steps:
            await production.warm_up()
            answers = await run_answers(
                questions, routes, llm, db, clinic, production, setup_name, model
            )
            verdicts = await run_judge(questions, answers)
        rows = answer_rows(questions, routes, answers, verdicts, model)
        write_summary(split, setup_name, model, retrieval, rows, len(questions))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test", "all"], default="test")
    parser.add_argument(
        "--steps",
        default="retrieval,answers",
        help="comma-separated: retrieval, answers (the router step always runs)",
    )
    args = parser.parse_args()
    sys.exit(asyncio.run(main(args.split, args.steps.split(","))))
